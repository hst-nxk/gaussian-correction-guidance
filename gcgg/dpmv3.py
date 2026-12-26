"""DPM-Solver-v3 (Zheng et al., NeurIPS 2023) as a solver of the pipeline (--solver dpmv3): the authors' sampler and their
empirical model statistics (EMS; third_party/DPM-Solver-v3/codebases/edm, setup_third_party.sh), called with the same
settings as in scripts/run_dpmv3.py, so that held-out selections and analytical teleportation apply to it as to every
other solver.

Settings of the official sample.py / sample.sh: uniform logSNR steps from 80 to 0.002, order 3, pseudo-order predictor
for 5 steps or fewer, corrector for 6 steps or fewer, lower order at the end, EMS 0.002_80.0_1200_1024 below 10 steps
and 0.002_80.0_120_4096 otherwise.  The output is the state at 0.002 and NFE = steps.

The EMS are tabulated on noise levels from 80 to 0.002, and the sampler rounds its time steps to these levels.  After a
teleportation the table stays as it is and only the time steps change: they start at the tabulated level nearest to the
selected one, where the exact Gaussian flow ends as well.  (The constructor's t_start would stretch the table instead.)"""
import os
import sys

S_MAX, S_MIN = 80.0, 0.002                              # range of the tabulated statistics


def _import(third_party="third_party"):
    root = os.path.abspath(os.path.join(third_party, "DPM-Solver-v3", "codebases", "edm"))
    if not os.path.isdir(os.path.join(root, "samplers")):
        raise FileNotFoundError(f"{root}/samplers not found: run bash setup_third_party.sh")
    if root not in sys.path:
        sys.path.insert(1, root)                        # after third_party/edm (torch_utils of the EDM pickles)
    from samplers.dpm_solver_v3 import DPM_Solver_v3
    from samplers.utils import NoiseScheduleEDM
    return DPM_Solver_v3, NoiseScheduleEDM, root


def ems_dir(model_name, nfe, root):
    sub = "0.002_80.0_1200_1024" if nfe < 10 else "0.002_80.0_120_4096"
    path = os.path.join(root, "statistics", model_name.replace("edm-cifar10-", "edm-cifar10-32x32-"), sub)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"no empirical model statistics for {model_name}: {path} (see setup_third_party.sh)")
    return path


def build(model, nfe, start=S_MAX, third_party="third_party", ems=None):
    """The official solver with nfe steps; start < 80: its time steps begin at the tabulated level nearest to start."""
    DPM_Solver_v3, NoiseScheduleEDM, root = _import(third_party)
    dev = str(model.device)
    solver = DPM_Solver_v3(ems or ems_dir(str(getattr(model, "name", "")), nfe, root), NoiseScheduleEDM(), steps=nfe,
                           t_start=S_MAX, t_end=S_MIN, skip_type="logSNR", device=dev)
    if start != S_MAX:
        if not S_MIN < start < S_MAX:
            raise ValueError(f"DPM-Solver-v3: the start level {start} is outside its statistics ({S_MIN}, {S_MAX})")
        steps = solver.get_time_steps("logSNR", t_T=float(start), t_0=S_MIN, N=nfe, device=dev)
        solver.indexes = solver.convert_to_indexes(steps)
        solver.timesteps = solver.convert_to_timesteps(solver.indexes, dev)
    return solver


def sample(solver, den, y, shape):
    """y: (B, d) states at the first level of the solver; den(y, s) -> D.  Returns the (B, d) states at 0.002."""
    B, n = y.shape[0], solver.steps

    def eps(x, t):
        s = float(t.reshape(-1)[0])
        v = x.reshape(B, -1)
        return ((v - den(v, s)) / s).reshape(x.shape)
    x = solver.sample(eps, y.reshape(B, *shape), order=3, p_pseudo=n <= 5, use_corrector=n <= 6, c_pseudo=False,
                      lower_order_final=True)
    return x.reshape(B, -1)
