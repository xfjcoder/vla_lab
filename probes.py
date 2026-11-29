"""Stage 1c robustness probes, in the style of LIBERO-Plus / LIBERO-PRO, applied to LeRobot's LIBERO envs.

Physical probes change the simulator after each reset (LIBERO rebuilds the model on every reset), so they
need the envs in this process (`use_async_envs=False`):
    camera   agentview camera moved sideways by `level` metres (orientation kept)
    light    the scene lights' diffuse intensity scaled by `level`
    objects  every free object moved by up to +-`level` metres in x and y (uniform), then left to settle
Observation probes act on what the policy sees:
    noise      Gaussian pixel noise, std `level` (images in [0, 1])
    paraphrase the instruction replaced by a hand-written paraphrase (level unused)
"""
import numpy as np

PHYSICAL = ("camera", "light", "objects")
SETTLE = {"camera": 1, "light": 1, "objects": 10}
NOOP = np.array([0, 0, 0, 0, 0, 0, -1], np.float32)

PARAPHRASE = {
    # LIBERO-Goal
    "put the bowl on the plate": "place the bowl onto the plate",
    "put the wine bottle on the rack": "move the wine bottle to the rack",
    "open the top drawer and put the bowl inside": "pull open the top drawer, then place the bowl in it",
    "put the cream cheese in the bowl": "place the cream cheese into the bowl",
    "put the wine bottle on top of the cabinet": "place the wine bottle on the cabinet's top",
    "push the plate to the front of the stove": "slide the plate in front of the stove",
    "turn on the stove": "switch the stove on",
    "put the bowl on the stove": "place the bowl onto the stove",
    "put the bowl on top of the cabinet": "place the bowl on the cabinet's top",
    "open the middle drawer of the cabinet": "pull open the cabinet's middle drawer",
    # LIBERO-Spatial
    "pick up the black bowl next to the cookie box and place it on the plate":
        "grab the black bowl beside the cookie box and put it on the plate",
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate":
        "grab the black bowl inside the wooden cabinet's top drawer and put it on the plate",
    "pick up the black bowl on the ramekin and place it on the plate":
        "grab the black bowl sitting on the ramekin and put it on the plate",
    "pick up the black bowl on the stove and place it on the plate":
        "grab the black bowl sitting on the stove and put it on the plate",
    "pick up the black bowl between the plate and the ramekin and place it on the plate":
        "grab the black bowl located between the plate and the ramekin and put it on the plate",
    "pick up the black bowl on the cookie box and place it on the plate":
        "grab the black bowl sitting on the cookie box and put it on the plate",
    "pick up the black bowl next to the plate and place it on the plate":
        "grab the black bowl beside the plate and put it on the plate",
    "pick up the black bowl next to the ramekin and place it on the plate":
        "grab the black bowl beside the ramekin and put it on the plate",
    "pick up the black bowl from table center and place it on the plate":
        "grab the black bowl in the middle of the table and put it on the plate",
    "pick up the black bowl on the wooden cabinet and place it on the plate":
        "grab the black bowl sitting on the wooden cabinet and put it on the plate",
}


def instruction(text, probe):
    if probe != "paraphrase":
        return text
    return PARAPHRASE[text.strip().lower()]


def apply_physical(env, probe, level, rng):
    """Perturb every sub-env of a LeRobot LocalVectorEnv (in-process) right after reset, then step no-op
    actions so that the returned observation shows the change. Returns that observation."""
    for le in env._envs:
        sim = le._env.env.sim
        m = sim.model
        if probe == "camera":
            m.cam_pos[m.camera_name2id("agentview")][1] += level
        elif probe == "light":
            m.light_diffuse[:] *= level
        elif probe == "objects":
            for j in range(m.njnt):
                if m.jnt_type[j] == 0:                                   # free joint: a movable object
                    adr = m.jnt_qposadr[j]
                    sim.data.qpos[adr:adr + 2] += rng.uniform(-level, level, 2)
        sim.forward()
    for _ in range(SETTLE[probe]):
        obs, *_ = env.step(np.tile(NOOP, (env.num_envs, 1)))
    return obs


def noisy(x, level, gen):
    """x: images in [0, 1]."""
    import torch
    return (x + level * torch.randn(x.shape, generator=gen)).clamp(0, 1)
