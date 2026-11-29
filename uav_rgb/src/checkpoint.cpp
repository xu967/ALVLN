// checkpoint 读写实现；格式见 include/uavrgb/checkpoint.hpp 的文件头注释。
#include "uavrgb/checkpoint.hpp"
#include "uavrgb/io_util.hpp"
#include "uavrgb/vln_head.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace uavrgb {
namespace {

constexpr char kMagic[8] = {'U', 'A', 'V', 'R', 'C', 'K', '0', '1'};
constexpr std::uint32_t kVersion = 9;     // v9 训练合同记录上一动作 dropout
constexpr std::uint32_t kMinVersion = 2;  // v2 没有 best_macro_f1，读回 -1

bool valid_weight_count(std::size_t nw, int num_classes) {
  return nw == 0 || nw == static_cast<std::size_t>(num_classes) ||
         (num_classes == kActionStopClasses && nw == static_cast<std::size_t>(kActionClasses));
}

[[noreturn]] void bad(const std::string& msg) {
  throw std::invalid_argument("checkpoint: " + msg);
}

void put_tensor(std::ofstream& f, const Tensor& t) {
  put_le<std::uint32_t>(f, static_cast<std::uint32_t>(t.ndim()));
  for (std::int64_t d : t.dims()) put_le<std::int64_t>(f, d);
  f.write(reinterpret_cast<const char*>(t.data()),
          static_cast<std::streamsize>(t.numel() * sizeof(float)));
}

// 读形状；与已有张量形状不一致时按 expect 报具体冲突（不覆盖、不重分配）。
void get_dims(std::ifstream& f, const std::string& name, std::vector<std::int64_t>& out_dims) {
  std::uint32_t nd = 0;
  get_le<std::uint32_t>(f, nd, "ndim");
  if (nd > 8) bad(name + ": ndim 异常 " + std::to_string(nd));
  out_dims.assign(nd, 0);
  for (std::uint32_t i = 0; i < nd; ++i) get_le<std::int64_t>(f, out_dims[i], "dims");
}
void get_floats(std::ifstream& f, Tensor& t, const std::string& name) {
  f.read(reinterpret_cast<char*>(t.data()),
         static_cast<std::streamsize>(t.numel() * sizeof(float)));
  if (f.gcount() != static_cast<std::streamsize>(t.numel() * sizeof(float))) {
    bad(name + ": 数据不足");
  }
}
void get_sha(std::ifstream& f, Sha256& h, const char* what) {
  f.read(reinterpret_cast<char*>(h.data()), 32);
  if (f.gcount() != 32) bad(std::string("读取不足: ") + what);
}
void check_shape(const std::string& name, const Tensor& t, const std::vector<std::int64_t>& dims) {
  if (t.dims() != dims) bad(name + ": 形状与模型不符");
}

// ReLU 会把 NaN 激活压成 0，NaN 权重可能一路训到 exit 0；checkpoint 是信任边界，
// 读入/写出都必须拒绝非有限值，否则坏模型会被静默保存并被 resume 继续使用。
void check_finite(const std::string& name, const Tensor& t) {
  for (std::size_t i = 0; i < t.numel(); ++i) {
    if (!std::isfinite(t[i])) {
      bad(name + ": 含非有限值（索引 " + std::to_string(i) + "）");
    }
  }
}

struct Header {
  std::uint32_t version = 0;
  std::uint32_t param_count = 0;
  std::int32_t in_h = 0, in_w = 0, in_c = 0, num_classes = 0;
};

// magic/version/结构元信息；load 与 read_checkpoint_meta 共用，避免两处格式走样。
Header read_header(std::ifstream& f) {
  char magic[8] = {};
  f.read(magic, sizeof magic);
  if (f.gcount() != static_cast<std::streamsize>(sizeof magic) ||
      std::memcmp(magic, kMagic, sizeof kMagic) != 0) {
    bad("magic 不符（不是 UAVRCK01）");
  }
  Header h;
  get_le<std::uint32_t>(f, h.version, "version");
  if (h.version < kMinVersion || h.version > kVersion) {
    bad("version 不支持: " + std::to_string(h.version));
  }
  get_le<std::uint32_t>(f, h.param_count, "param_count");
  get_le<std::int32_t>(f, h.in_h, "in_h");
  get_le<std::int32_t>(f, h.in_w, "in_w");
  get_le<std::int32_t>(f, h.in_c, "in_c");
  get_le<std::int32_t>(f, h.num_classes, "num_classes");
  if (h.in_h <= 0 || h.in_w <= 0 || h.in_c <= 0 || h.num_classes <= 0) {
    bad("结构元信息非正数");
  }
  if (h.in_c > kMaxInC) bad("in_c 非法（只支持 3/6）");
  return h;
}

// v6 把 aux_classes/prev_dim 放在 v5 契约之后；更早的版本都没有这两个分支。
struct V6Fields {
  std::int32_t aux_classes = 0, prev_dim = 0;
};
V6Fields read_v6(std::ifstream& f, std::uint32_t version) {
  V6Fields v;
  if (version < 6) return v;
  get_le<std::int32_t>(f, v.aux_classes, "aux_classes");
  get_le<std::int32_t>(f, v.prev_dim, "prev_dim");
  if (v.aux_classes < 0 || v.aux_classes > kMaxAuxClasses || v.prev_dim < 0 ||
      v.prev_dim > kMaxPrevDim) {
    bad("aux_classes/prev_dim 非法");
  }
  return v;
}

struct V7Fields {
  Sha256 aux_sidecar_sha256{};
  float stop_threshold = kDefaultStopThreshold;
};
V7Fields read_v7(std::ifstream& f, std::uint32_t version) {
  V7Fields v;
  if (version < 7) return v;
  get_sha(f, v.aux_sidecar_sha256, "aux_sidecar_sha256");
  get_le<float>(f, v.stop_threshold, "stop_threshold");
  if (!std::isfinite(v.stop_threshold) || v.stop_threshold <= 0.0f || v.stop_threshold >= 1.0f) {
    bad("stop_threshold 非法（须在 (0, 1) 内）");
  }
  return v;
}

// v4 把 text_dim 放在 best_macro_f1 之后（新版本只追加，旧偏移不变）。
std::int32_t read_text_dim(std::ifstream& f, std::uint32_t version) {
  if (version < 4) return 0;
  std::int32_t text_dim = 0;
  get_le<std::int32_t>(f, text_dim, "text_dim");
  if (text_dim < 0 || text_dim > kMaxTextDim) bad("text_dim 非法");
  return text_dim;
}

// 读 v5 定长 113 B 训练契约；返回该契约是否由真实训练填写（非测试直接写出的全零占位）。
bool read_v5_contract(std::ifstream& f, CheckpointContract& c, std::uint32_t version) {
  get_sha(f, c.dataset_sha256, "dataset_sha256");
  std::uint8_t flags = 0;
  get_le<std::uint8_t>(f, flags, "contract_flags");
  c.drop_collision = (flags & 1u) != 0;
  get_sha(f, c.soft_targets_sha256, "soft_targets_sha256");
  get_le<float>(f, c.distill_alpha, "distill_alpha");
  get_le<float>(f, c.lr, "contract_lr");
  std::uint32_t seed = 0;
  get_le<std::uint32_t>(f, seed, "contract_seed");
  c.seed = static_cast<unsigned>(seed);
  get_le<std::int32_t>(f, c.batch, "contract_batch");
  get_sha(f, c.split_scheme_sha256, "split_scheme_sha256");
  if (version >= 9) {
    get_le<float>(f, c.prev_action_dropout, "prev_action_dropout");
  }
  if (!std::isfinite(c.distill_alpha) || !std::isfinite(c.lr) ||
      !std::isfinite(c.prev_action_dropout)) {
    bad("训练契约含非有限值");
  }
  if (c.prev_action_dropout < 0.0f || c.prev_action_dropout >= 1.0f) {
    bad("prev_action_dropout 须在 [0, 1) 内");
  }
  return !(c.lr == 0.0f && c.batch == 0 && c.dataset_sha256 == Sha256{});
}

}  // namespace

TrainState make_train_state(const CnnModel& model, float lr) {
  TrainState st;
  for (const Tensor* p : cnn_params(model)) st.adam.push_back(adam_make(*p, lr));
  return st;
}

void save_checkpoint(const std::string& path, const CnnModel& model, const TrainState& st) {
  const std::vector<const Tensor*> ps = cnn_params(model);
  if (st.adam.size() != ps.size()) bad("Adam 状态数与参数数不一致");

  // 先写临时文件再 rename：中途失败不会留下半截 checkpoint 覆盖掉旧的。
  const std::string tmp = path + ".tmp";
  std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
  if (!f) throw std::runtime_error("checkpoint: 无法写 " + tmp);
  f.write(kMagic, sizeof kMagic);
  put_le<std::uint32_t>(f, kVersion);
  put_le<std::uint32_t>(f, static_cast<std::uint32_t>(ps.size()));
  put_le<std::int32_t>(f, model.in_h);
  put_le<std::int32_t>(f, model.in_w);
  put_le<std::int32_t>(f, model.c1.in);
  put_le<std::int32_t>(f, model.fc.out);
  put_le<std::uint32_t>(f, static_cast<std::uint32_t>(st.adam[0].t));
  put_le<std::uint32_t>(f, static_cast<std::uint32_t>(st.epoch));
  if (!valid_weight_count(st.class_weights.size(), model.fc.out)) {
    bad("class_weights 长度与 num_classes 不符");
  }
  if (!std::isfinite(st.stop_threshold) || st.stop_threshold <= 0.0f || st.stop_threshold >= 1.0f) {
    bad("stop_threshold 非法（须在 (0, 1) 内）");
  }
  put_le<std::uint32_t>(f, static_cast<std::uint32_t>(st.class_weights.size()));
  for (float w : st.class_weights) put_le<float>(f, w);
  put_le<float>(f, st.best_macro_f1);
  put_le<std::int32_t>(f, model.text_dim);  // v4 追加，放在 best 之后：旧版本读端不受影响
  // v5 训练契约 113 B，v9 在末尾追加上一动作 dropout。
  f.write(reinterpret_cast<const char*>(st.contract.dataset_sha256.data()), 32);
  put_le<std::uint8_t>(f, st.contract.drop_collision ? 1 : 0);
  f.write(reinterpret_cast<const char*>(st.contract.soft_targets_sha256.data()), 32);
  put_le<float>(f, st.contract.distill_alpha);
  put_le<float>(f, st.contract.lr);
  put_le<std::uint32_t>(f, static_cast<std::uint32_t>(st.contract.seed));
  put_le<std::int32_t>(f, st.contract.batch);
  f.write(reinterpret_cast<const char*>(st.contract.split_scheme_sha256.data()), 32);
  put_le<float>(f, st.contract.prev_action_dropout);
  put_le<std::int32_t>(f, model.aux_classes);  // v6 追加，放在契约之后：v5 读端的偏移不变
  put_le<std::int32_t>(f, model.prev_dim);
  f.write(reinterpret_cast<const char*>(st.aux_sidecar_sha256.data()), 32);  // v7 追加（36 B）
  put_le<float>(f, st.stop_threshold);

  for (std::size_t i = 0; i < ps.size(); ++i) {
    check_finite("param[" + std::to_string(i) + "]", *ps[i]);
    put_tensor(f, *ps[i]);
  }
  for (const Adam& a : st.adam) {
    check_finite("adam.m", a.m);
    f.write(reinterpret_cast<const char*>(a.m.data()),
            static_cast<std::streamsize>(a.m.numel() * sizeof(float)));
  }
  for (const Adam& a : st.adam) {
    check_finite("adam.v", a.v);
    f.write(reinterpret_cast<const char*>(a.v.data()),
            static_cast<std::streamsize>(a.v.numel() * sizeof(float)));
  }
  f.flush();
  if (!f) throw std::runtime_error("checkpoint: 写入失败 " + tmp);
  f.close();
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (ec) throw std::runtime_error("checkpoint: rename 失败 " + path);
}

CheckpointMeta read_checkpoint_meta(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("checkpoint: 无法打开 " + path);
  const Header h = read_header(f);
  // 跳过 adam_t/epoch/class_weights/best_macro_f1 才到 text_dim。
  std::uint32_t t = 0, epoch = 0, nw = 0;
  get_le<std::uint32_t>(f, t, "adam_t");
  get_le<std::uint32_t>(f, epoch, "epoch");
  get_le<std::uint32_t>(f, nw, "class_weight_count");
  if (!valid_weight_count(nw, h.num_classes)) bad("class_weights 数量不符");
  for (std::uint32_t i = 0; i < nw; ++i) {
    float w = 0.0f;
    get_le<float>(f, w, "class_weight");
  }
  if (h.version >= 3) {
    float best = -1.0f;
    get_le<float>(f, best, "best_macro_f1");
  }
  const std::int32_t text_dim = read_text_dim(f, h.version);
  bool has_drop = false, drop = false;
  if (h.version >= 5) {
    CheckpointContract c;
    has_drop = read_v5_contract(f, c, h.version);
    drop = c.drop_collision;
  }
  const V6Fields v6 = read_v6(f, h.version);
  const V7Fields v7 = read_v7(f, h.version);
  return {h.in_h, h.in_w, h.in_c, h.num_classes, text_dim, v6.aux_classes, v6.prev_dim,
          has_drop, drop, v7.aux_sidecar_sha256, v7.stop_threshold};
}

void load_checkpoint(const std::string& path, CnnModel& model, TrainState& st) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("checkpoint: 无法打开 " + path);
  const Header h = read_header(f);
  const std::uint32_t version = h.version;
  if (h.in_h != model.in_h || h.in_w != model.in_w || h.in_c != model.c1.in ||
      h.num_classes != model.fc.out) {
    bad("模型结构不符（ckpt " + std::to_string(h.in_c) + "x" + std::to_string(h.in_h) + "x" +
        std::to_string(h.in_w) + "->" + std::to_string(h.num_classes) + "）");
  }

  const std::vector<Tensor*> ps = cnn_params(model);
  if (h.param_count != ps.size() || st.adam.size() != ps.size()) bad("参数个数不符");

  std::uint32_t t = 0;
  std::uint32_t epoch = 0;
  get_le<std::uint32_t>(f, t, "adam_t");
  get_le<std::uint32_t>(f, epoch, "epoch");
  st.epoch = static_cast<int>(epoch);

  std::uint32_t nw = 0;
  get_le<std::uint32_t>(f, nw, "class_weight_count");
  if (!valid_weight_count(nw, model.fc.out)) bad("class_weights 数量不符");
  st.class_weights.resize(nw);
  for (float& w : st.class_weights) {
    get_le<float>(f, w, "class_weight");
    if (!(w >= 0.0f) || !std::isfinite(w)) bad("class_weights 含非有限/负值");
  }
  st.best_macro_f1 = -1.0f;
  if (version >= 3) {
    get_le<float>(f, st.best_macro_f1, "best_macro_f1");
    if (!std::isfinite(st.best_macro_f1) || st.best_macro_f1 < -1.0f) {
      bad("best_macro_f1 非法");
    }
  }
  const std::int32_t ck_text_dim = read_text_dim(f, version);
  if (ck_text_dim != model.text_dim) {
    bad("text_dim 与模型不符（ckpt " + std::to_string(ck_text_dim) + " vs 模型 " +
        std::to_string(model.text_dim) + "）");
  }
  if (version >= 5) {
    (void)read_v5_contract(f, st.contract, version);
    st.contract_present = true;
  }
  const V6Fields v6 = read_v6(f, version);
  if (v6.aux_classes != model.aux_classes || v6.prev_dim != model.prev_dim) {
    bad("aux_classes/prev_dim 与模型不符（ckpt " + std::to_string(v6.aux_classes) + "/" +
        std::to_string(v6.prev_dim) + " vs 模型 " + std::to_string(model.aux_classes) + "/" +
        std::to_string(model.prev_dim) + "）");
  }
  const V7Fields v7 = read_v7(f, version);
  st.aux_sidecar_sha256 = v7.aux_sidecar_sha256;
  st.stop_threshold = v7.stop_threshold;

  std::vector<std::int64_t> dims;
  for (std::size_t i = 0; i < ps.size(); ++i) {
    get_dims(f, "param", dims);
    if (ps[i] == &model.fc.W && dims != ps[i]->dims() && version <= 7) {
      bad("旧版全展平权重需使用对应版本的推理/训练程序（当前为三带列池化）");
    }
    check_shape("param[" + std::to_string(i) + "]", *ps[i], dims);
    get_floats(f, *ps[i], "param");
    check_finite("param[" + std::to_string(i) + "]", *ps[i]);
  }
  // m/v 落盘时不带形状头（顺序与参数一致），但本地张量必须与参数同形，否则 float 流错位。
  for (std::size_t i = 0; i < st.adam.size(); ++i) {
    check_shape("adam.m", st.adam[i].m, ps[i]->dims());
    get_floats(f, st.adam[i].m, "adam.m");
    check_finite("adam.m", st.adam[i].m);
  }
  for (std::size_t i = 0; i < st.adam.size(); ++i) {
    check_shape("adam.v", st.adam[i].v, ps[i]->dims());
    get_floats(f, st.adam[i].v, "adam.v");
    check_finite("adam.v", st.adam[i].v);
  }
  for (Adam& a : st.adam) a.t = static_cast<int>(t);
  if (f.peek() != std::char_traits<char>::eof()) bad("文件尾部有多余数据");
}

}  // namespace uavrgb
