# GitHub 发布说明

每次发布都在本页顶部添加中文说明，保留历史条目，不按日期另建提交说明。详细实验及验证记录从相应条目链接。

## 2026-12-04：固定发布说明入口

新增本页，并在 [CLAUDE.md](CLAUDE.md) 中登记维护方式。本次只改文档，未改代码、未训练。

## 2026-12-04：单阶段直接 VLN v1

冻结 DINO-B 离线验证：动作正确 544/1019，macro F1 0.3698；13 个应停样本均未命中，另有 2 次误停。没有实际 CF-SITL 闭环成功率或视频，全量门禁未完成。

源提交：db9bd8e33e62a6cbcae420f3f6dadcc9c54cb17a；[GitHub 镜像提交 2541d36efc535137c4a42275a785cee2a1f353b8](https://github.com/xu967/ALVLN/commit/2541d36efc535137c4a42275a785cee2a1f353b8)；[详细工作日志](docs/worklog/2026-12-04-1221-direct-v1.md)。
