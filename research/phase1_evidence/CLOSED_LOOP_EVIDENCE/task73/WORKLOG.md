# Task 73: isolated v1 simulation (internal worklog; not a release)

## 做了什么
Canonical source key sage3d_839992/tr_1/1: route index 5/instruction 1 remapped to 0/0. Isolated pool=1, requested=1, text/name/proof all match. Source route split train; collect_val manifest split val. CLI instruction=None, all_instructions=False, skip=0, seed=0; defaults split=None/limit=0 become [train]/1 under direct_dino. CPU probe with val yielded no episodes, but real CLI disallows val. With CUDA hidden real CLI reported CUDA required (exit 2), not NameError. needs_policy assigned before use.

Fixture-relative collision_mesh.ply was absent; authorized source scene mesh exists. apply_patch: proto/direct_dino_route.py compares collision configuration to SHA-verified source; sim/3dgs/run_vln.py resolves the attested mesh at source path in memory and rejects missing files; proto/test_direct_dino_route.py adds rejection regression for replaced geometry. Fixture, weights and routes unchanged. Policy callback ignores depth and state; adapter passes only RGB, instruction tokens and recurrent hidden state to model.act. Waypoint/path/mesh are used by simulation and scoring, not supplied to the model.

## 验证到哪一步
CPU: proto.test_direct_dino_adapter and proto.test_direct_dino_route ran 24 tests successfully. GPU: val worker finished first. Exactly one episode; timeout wrapper 240s, runner wall time 53.1s, DONE rc=0 at 18:38:19 +08. v1 checkpoint SHA256 0cea7cf67e32b0f99e632964e0e05509944c6ea08ffe947a18f04190ffa705a0. CF-SITL profile cf_sitl_v1:0f948460:lib31, 640x640/60 degrees, hold=.5, explicit stop. 75 steps, YAW_LEFT=38, YAW_RIGHT=37, no forward, no STOP, no collision. SR/OSR/SPL=0; NE=4.5768806356m; nDTW=.0891438935. n_requested=1, n_failed=0. No wall timeout. Output: episode/vln_eval.json; episode/sage3d_839992/tr_1_0/views.mp4 decoded 390 frames, 1280x720, 10 fps, SHA256 95662181a63c425de22023073aa67ac662c95b5e92a2b1066ab9db49d69ac9e0. run.log SHA256 1e812b5f3b5511fa5ca31d1f57b18d8c2c2b6297d5f738d0467db76efac6d863.

## 没做什么
No training, Git, publication, upload, holdout, hardware flight, or second simulation. Dev route from collect_val used during v1 model selection: smoke only, not a held-out evaluation. Prior failure argv/trace was not available; no claim that its cause was this asset or NameError.
