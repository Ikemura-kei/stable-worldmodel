"""Runs a policy against a pool of vectorized environments.

``World`` bundles three things:

1. A batched simulator (``EnvPool``) that steps N envs in parallel and
   can skip terminated envs via a mask.
2. A preprocessing pipeline (``MegaWrapper``) that resizes pixels,
   lifts everything into the info dict, and applies optional transforms.
3. A rollout loop that drives ``policy.get_action(infos)`` and handles
   resets, per-env termination, and episode accounting.

Quick start::

    import stable_worldmodel as swm

    world = swm.World('swm/PushT-v1', num_envs=4, image_shape=(64, 64))
    world.set_policy(policy)

    # Record expert episodes to disk.
    world.collect('data.lance', episodes=500, seed=0)

    # Evaluate a policy over a fixed number of episodes.
    results = world.evaluate(episodes=100, seed=42)

    # Evaluate from dataset-defined start/goal states (one env per episode).
    results = world.evaluate(
        dataset=ds,
        episodes_idx=[0, 1, 2, 3],
        start_steps=[0, 10, 20, 30],
        goal_offset=30,
        eval_budget=50,
        video='videos/',
    )
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from stable_worldmodel.policy import Policy

from .env_pool import EnvPool
from ..wrapper import MegaWrapper


RESET_MODES = ('auto', 'wait')


def _make_env(env_name, max_episode_steps, wrappers, **kwargs):
    kwargs.setdefault('render_mode', 'rgb_array')
    env = gym.make(env_name, max_episode_steps=max_episode_steps, **kwargs)
    for wrapper in wrappers:
        env = wrapper(env)
    return env


class World:
    """Drive a policy through a pool of preprocessed envs.

    After construction, ``world.envs`` is an ``EnvPool`` of ``num_envs``
    environments, each wrapped by ``MegaWrapper`` (and any ``extra_wrappers``
    you pass). Attach a policy with ``set_policy(...)`` and then call
    ``collect()`` or ``evaluate()`` to run rollouts.

    Attributes populated during a run:
        infos: Stacked info dict from the last reset/step. Tensor/array
            values have shape ``(num_envs, 1, ...)``.
        rewards, terminateds, truncateds: Per-env step outputs from the
            last ``step()``. Shape ``(num_envs,)``.

    Args:
        env_name: Gymnasium id registered for the target env
            (e.g. ``'swm/PushT-v1'``).
        num_envs: Number of parallel envs in the pool.
        image_shape: ``(H, W)`` that pixels/goal are resized to.
        max_episode_steps: Per-env step cap before truncation.
        goal_conditioned: If True, the goal key is kept separate from
            regular observations (controls ``MegaWrapper.separate_goal``).
        extra_wrappers: Additional ``gym.Wrapper`` factories applied
            after ``MegaWrapper``.
        image_transform: Optional callable applied to pixels inside
            ``MegaWrapper``.
        goal_transform: Optional callable applied to the goal inside
            ``MegaWrapper``.
        image_resample: PIL resample mode for pixel/goal resizing
            (``'nearest'``, ``'bilinear'``, ...). Defaults to bilinear;
            use ``'nearest'`` for crisp pixel-art envs (e.g. Craftax).
        **kwargs: Forwarded to ``gym.make`` (e.g. ``render_mode``).
    """

    def __init__(
        self,
        env_name: str,
        num_envs: int,
        image_shape: tuple[int, int],
        max_episode_steps: int = 100,
        goal_conditioned: bool = True,
        extra_wrappers: list | None = None,
        image_transform: Callable | None = None,
        goal_transform: Callable | None = None,
        image_resample: str | int | None = None,
        **kwargs: Any,
    ):
        wrappers = [
            partial(
                MegaWrapper,
                image_shape=image_shape,
                pixels_transform=image_transform,
                goal_transform=goal_transform,
                separate_goal=goal_conditioned,
                image_resample=image_resample,
            ),
            *(extra_wrappers or []),
        ]
        env_fn = partial(
            _make_env, env_name, max_episode_steps, wrappers, **kwargs
        )
        self.envs = EnvPool([env_fn] * num_envs)
        self.policy: Policy | None = None
        self.infos: dict = {}
        self.rewards: np.ndarray | None = None
        self.terminateds: np.ndarray | None = None
        self.truncateds: np.ndarray | None = None

    @property
    def num_envs(self) -> int:
        """Number of envs in the pool."""
        return self.envs.num_envs

    def close(self) -> None:
        """Close all envs and release their resources."""
        self.envs.close()

    def set_policy(self, policy: Policy) -> None:
        """Attach a policy and configure it for this world's envs.

        Calls ``policy.set_env(self.envs)``. If the policy exposes a
        ``seed`` attribute and ``set_seed`` method, the seed is applied.
        """
        self.policy = policy
        self.policy.set_env(self.envs)
        if hasattr(self.policy, 'seed') and self.policy.seed is not None:
            self.policy.set_seed(self.policy.seed)

    def reset(self, seed=None, options=None) -> None:
        """Reset every env and refresh ``self.infos``.

        Clears ``terminateds``/``truncateds`` back to all-False.
        """
        _, self.infos = self.envs.reset(seed=seed, options=options)
        self.terminateds = np.zeros(self.num_envs, dtype=bool)
        self.truncateds = np.zeros(self.num_envs, dtype=bool)

    def evaluate(
        self,
        episodes: int | None = None,
        seed: int | None = None,
        options: dict | None = None,
        video: str | Path | None = None,
        reset_mode: str | None = None,
        dataset: Any = None,
        episodes_idx: list[int] | None = None,
        start_steps: list[int] | None = None,
        goal_offset: int | None = None,
        eval_budget: int | None = None,
        callables: list[dict] | None = None,
        compute_prediction_mse: bool = False,
    ) -> dict:
        """Run the attached policy and return aggregated metrics.

        Two modes of operation:

        * **Episodic (default)**: set ``episodes`` to the number of
          episodes to roll out. Terminated envs are auto-reset until the
          target count is reached.

        * **Dataset-driven**: pass ``dataset`` with ``episodes_idx`` /
          ``start_steps`` / ``goal_offset`` / ``eval_budget``. Each env
          is seeded from one dataset episode, starts at
          ``start_steps[i]`` and targets the state at
          ``start_steps[i] + goal_offset``. Run length is capped at
          ``eval_budget`` steps. Requires ``num_envs == len(episodes_idx)``.

        Args:
            episodes: Total episodes to roll out (episodic mode).
            seed: Base seed. Per-env seeds are derived by offsetting it.
            options: Reset options forwarded to ``envs.reset``.
            video: Directory to write one mp4 per episode/env (optional).
            reset_mode: ``'auto'`` (reset terminated envs) or ``'wait'``
                (freeze terminated envs and stop when all are done).
                Defaults to ``'auto'`` for episodic eval and ``'wait'``
                for dataset eval.
            dataset: Source dataset for dataset-driven eval.
            episodes_idx: Dataset episode indices, one per env.
            start_steps: Starting step within each dataset episode.
            goal_offset: Offset from each start step that defines the goal.
            eval_budget: Max env steps per episode in dataset mode.
            callables: Per-env setup calls applied on the unwrapped env
                after reset. Each spec is
                ``{'method': name, 'args': {arg_name: {'value': ...,
                'in_dataset': bool}}}``; if ``in_dataset`` is True, the
                ``value`` names a key in the sliced dataset state and the
                per-env value is deep-copied in.
            compute_prediction_mse: If True, also compute autoregressive
                embedding MSE using the same dataset. Only applicable in
                dataset-driven mode. Results are added under the
                ``'prediction_mse'`` key. For standalone MSE evaluation
                call :meth:`evaluate_prediction_mse` directly.

        Returns:
            A dict with ``'success_rate'`` (percent), ``'episode_successes'``
            (per-episode bool/uint array), and ``'seeds'`` used for reset.
            If ``compute_prediction_mse=True``, also contains
            ``'prediction_mse'``.
        """
        if dataset is not None:
            mode = reset_mode or 'wait'
            return self._evaluate_from_dataset(
                dataset,
                episodes_idx,
                start_steps,
                goal_offset,
                eval_budget,
                callables,
                video,
                mode,
                compute_prediction_mse=compute_prediction_mse,
            )
        mode = reset_mode or 'auto'
        return self._evaluate(episodes, seed, options, video, mode)

    def evaluate_prediction_mse(self, dataset: Any) -> dict:
        """Evaluate autoregressive embedding MSE from a dataset.

        Uses ``self.policy`` as the world model over all episodes. Context
        window size and image resize target are inferred from the model.
        Prediction horizon spans the full episode (context to episode end).

        The dataset must be a ``swm.data`` reader loaded with the desired
        frameskip. MSE preprocessing transforms are applied automatically.

        Args:
            dataset: Loaded ``swm.data`` dataset object (e.g. from
                ``swm.data.load_dataset(...)``).

        Returns:
            A dict with keys ``mean``, ``std``, ``min``, ``max``,
            ``steps``, ``all_mse``, ``n_context``, ``n_pred_steps``,
            and ``n_episodes``.
        """
        return self._compute_prediction_mse(dataset)

    def _compute_prediction_mse(
        self,
        dataset: Any,
        episodes_idx: list[int] | None = None,
        start_steps: list[int] | None = None,
    ) -> dict:
        """Autoregressive embedding MSE using ``self.policy`` as the world model.

        Sets MSE preprocessing transforms on the dataset in place, then
        iterates episodes via ``load_episode``. Frameskip is read from
        ``dataset.frameskip``; context size and image size are inferred from
        the model.

        Args:
            dataset: Loaded ``swm.data`` dataset object.
            episodes_idx: Episode indices to evaluate. If ``None``, all
                episodes in the dataset are used.
            start_steps: Starting raw step within each episode (parallel to
                ``episodes_idx``). If ``None``, each episode starts at step 0.
                Converted to effective steps via ``frameskip`` internally.
        """
        import torch.nn.functional as F
        from tqdm import tqdm

        from stable_worldmodel.data import column_normalizer

        try:
            from stable_pretraining import data as dt
        except ImportError as e:
            raise ImportError(
                'stable_pretraining is required for prediction MSE evaluation.'
            ) from e

        if self.policy is None:
            raise RuntimeError('No policy set.')

        model = self.policy
        device = next(model.parameters()).device

        # Context size from model
        if hasattr(model, 'predictor') and hasattr(model.predictor, 'num_frames'):
            n_context = model.predictor.num_frames
        elif hasattr(model, 'history_size'):
            n_context = model.history_size
        else:
            raise AttributeError(
                'Cannot infer context size from model. '
                'Expected model.predictor.num_frames (LeWM) or model.history_size.'
            )

        # Frameskip lives on the dataset
        frameskip = getattr(dataset, 'frameskip', 1)

        # Image size from model encoder config (ViT/DINOv2 exposes config.image_size)
        _encoder_cfg = getattr(getattr(model, 'encoder', None), 'config', None)
        image_size = getattr(_encoder_cfg, 'image_size', 224)

        # Apply MSE preprocessing transforms in place
        keys_in_dataset = set(getattr(dataset, 'column_names', ('pixels', 'action')))
        imagenet = dt.dataset_stats.ImageNet
        _transforms = [
            dt.transforms.ToImage(**imagenet, source='pixels', target='pixels'),
            dt.transforms.Resize(image_size, source='pixels', target='pixels'),
        ]
        for col in keys_in_dataset:
            if col != 'pixels' and not col.startswith('pixels_'):
                _transforms.append(column_normalizer(dataset, col, col))
        dataset.transform = dt.transforms.Compose(*_transforms)

        if episodes_idx is None:
            all_ep_indices = sorted(set(ep for ep, _ in dataset.clip_indices))
            start_steps_eff = [0] * len(all_ep_indices)
        else:
            all_ep_indices = list(episodes_idx)
            # Convert raw start steps to effective (frameskip-adjusted) steps
            _raw_starts = start_steps if start_steps is not None else [0] * len(episodes_idx)
            start_steps_eff = [s // frameskip for s in _raw_starts]

        if not all_ep_indices:
            raise RuntimeError('No episodes found in dataset.')

        _CORE_KEYS = {'pixels', 'action'}
        # Pre-collect per-episode MSE lists; None means episode was too short
        all_mse: list[list[float] | None] = []

        model.eval()
        with torch.no_grad():
            for ep_idx, t_start in tqdm(
                zip(all_ep_indices, start_steps_eff),
                total=len(all_ep_indices),
                desc='Computing prediction MSE',
            ):
                ep = dataset.load_episode(ep_idx)

                # pixels: (T_eff, C, H, W)  — frameskip-downsampled inside load_episode
                # action: (T_raw, raw_action_dim) — NOT frameskipped; group manually
                T_eff = ep['pixels'].shape[0] - t_start
                if T_eff <= n_context:
                    all_mse.append(None)  # keep index alignment with episodes_idx
                    continue

                raw_action_dim = ep['action'].shape[-1]
                # Slice from t_start (effective) to end
                actions_raw = ep['action'][t_start * frameskip : (t_start + T_eff) * frameskip]
                actions = actions_raw.reshape(T_eff, frameskip * raw_action_dim)
                pixels = ep['pixels'][t_start : t_start + T_eff]  # (T_eff, C, H, W)
                extra = {
                    k: v[t_start : t_start + T_eff] for k, v in ep.items()
                    if k not in _CORE_KEYS and isinstance(v, torch.Tensor)
                }

                batch_pixels = pixels.unsqueeze(0)   # (1, T_eff, C, H, W)
                batch_actions = actions.unsqueeze(0)  # (1, T_eff, action_dim)

                info = {
                    'pixels': batch_pixels[:, :n_context].unsqueeze(1).to(device),
                    'action': batch_actions[:, :n_context].unsqueeze(1).to(device),
                }
                for k, v in extra.items():
                    info[k] = v[:n_context].unsqueeze(0).unsqueeze(1).to(device)

                info = model.rollout(
                    info, batch_actions.unsqueeze(1).to(device), history_size=n_context
                )
                pred_emb = info['predicted_emb'][0, 0]  # (T_eff, D)

                gt_batch = {
                    'pixels': batch_pixels.to(device),
                    'action': batch_actions.to(device),
                }
                for k, v in extra.items():
                    gt_batch[k] = v.unsqueeze(0).to(device)
                model.encode(gt_batch)
                gt_emb = gt_batch['emb'][0]  # (T_eff, D)

                step_mse = [
                    F.mse_loss(
                        pred_emb[t] if t < pred_emb.shape[0] else pred_emb[-1],
                        gt_emb[t],
                    ).item()
                    for t in range(n_context, T_eff)
                ]
                all_mse.append(step_mse)

        valid = [s for s in all_mse if s is not None]
        if not valid:
            raise RuntimeError('All episodes shorter than n_context — no MSE computed.')

        # Pad to uniform length with NaN; None entries (too-short episodes) remain all NaN
        max_len = max(len(s) for s in valid)
        arr = np.full((len(all_mse), max_len), np.nan)
        for i, s in enumerate(all_mse):
            if s is not None:
                arr[i, : len(s)] = s

        steps = np.arange(1, max_len + 1)
        return {
            'all_mse': arr,
            'mean': np.nanmean(arr, axis=0),
            'std': np.nanstd(arr, axis=0),
            'min': np.nanmin(arr, axis=0),
            'max': np.nanmax(arr, axis=0),
            'steps': steps,
            'n_context': n_context,
            'n_pred_steps': max_len,
            'n_episodes': len(all_mse),
        }

    def collect(
        self,
        path: str | Path | None = None,
        episodes: int = 0,
        seed: int | None = None,
        options: dict | None = None,
        format: str = 'lance',
        writer: Any = None,
    ) -> None:
        """Roll out ``episodes`` and dump their trajectories.

        Pass either ``path`` (a registered format writer is constructed for
        you) **or** ``writer`` (a pre-built object implementing the
        :class:`~stable_worldmodel.data.Writer` protocol — for example a
        :class:`~stable_worldmodel.data.ReplayBuffer` to fill in-memory).

        Each info key becomes a column. Leading length-1 time dims are
        squeezed. Columns starting with ``_`` (e.g. ``_needs_flush``)
        are skipped.

        Args:
            path: Output path (file or directory, depending on the format).
                Parent dirs are auto-created. Mutually exclusive with
                ``writer``.
            episodes: Number of episodes to record.
            seed: Base seed for env resets.
            options: Reset options forwarded to ``envs.reset``.
            format: Registered format name (default ``'lance'``); ignored
                when ``writer`` is provided. See
                :func:`stable_worldmodel.data.list_formats` for available
                writers; new formats can be added via
                :func:`stable_worldmodel.data.register_format`.
            writer: A pre-built writer (e.g. ``ReplayBuffer``) to fill
                directly. Mutually exclusive with ``path``.
        """
        from tqdm import tqdm

        from stable_worldmodel.data.format import get_format

        if (path is None) == (writer is None):
            raise ValueError(
                'World.collect: pass exactly one of `path` or `writer`.'
            )

        if writer is None:
            writer_cm = get_format(format).open_writer(path)
        else:
            writer_cm = writer

        buffers = [defaultdict(list) for _ in range(self.num_envs)]

        def on_step(world):
            for col, data in world.infos.items():
                if col.startswith('_'):
                    continue
                if not isinstance(data, (np.ndarray, torch.Tensor)):
                    continue
                if data.ndim > 1 and data.shape[1] == 1:
                    if isinstance(data, torch.Tensor):
                        data = data.squeeze(1)
                    else:
                        data = np.squeeze(data, axis=1)
                for i in range(world.num_envs):
                    val = data[i]
                    if isinstance(val, torch.Tensor):
                        val = val.detach().cpu().numpy()
                    elif isinstance(val, np.ndarray):
                        val = val.copy()
                    buffers[i][col].append(val)

        with (
            writer_cm as w,
            tqdm(total=episodes, desc='Recording') as pbar,
        ):

            def episode_iter():
                for env_idx, _ in self._run_iter(
                    episodes=episodes,
                    seed=seed,
                    options=options,
                    mode='auto',
                    on_step=on_step,
                ):
                    ep = {k: list(v) for k, v in buffers[env_idx].items()}
                    buffers[env_idx].clear()
                    if 'action' in ep:
                        ep['action'].append(ep['action'].pop(0))
                    pbar.update(1)
                    yield ep

            w.write_episodes(episode_iter())

    def _run(
        self,
        episodes: int | None = None,
        max_steps: int | None = None,
        seed: int | None = None,
        options: dict | None = None,
        mode: str = 'auto',
        on_step=None,
        on_done=None,
    ) -> None:
        """Drive the policy. Thin wrapper around :meth:`_run_iter` that
        invokes ``on_done(env_idx, ep_idx, world)`` for each completion."""
        for env_idx, ep_count in self._run_iter(
            episodes=episodes,
            max_steps=max_steps,
            seed=seed,
            options=options,
            mode=mode,
            on_step=on_step,
        ):
            if on_done:
                on_done(env_idx, ep_count, self)

    def _run_iter(
        self,
        episodes: int | None = None,
        max_steps: int | None = None,
        seed: int | None = None,
        options: dict | None = None,
        mode: str = 'auto',
        on_step=None,
    ):
        """Drive the policy and yield ``(env_idx, ep_count)`` on each
        episode completion. Letting callers consume completions as a
        generator is what makes streaming writes possible without threading.
        """
        assert mode in RESET_MODES, f'reset_mode must be one of {RESET_MODES}'

        if self.policy is None:
            raise RuntimeError('No policy set.')
        if episodes is None and max_steps is None:
            raise ValueError('Provide episodes or max_steps (or both).')

        if seed is not None or options is not None:
            self.reset(seed=seed, options=options)

        alive = np.ones(self.num_envs, dtype=bool)
        next_seed = seed + self.num_envs if seed is not None else None
        ep_count = 0

        for t in range(max_steps if max_steps is not None else 2**63):
            actions = self._get_actions()

            mask = alive if not alive.all() else None
            _, self.rewards, self.terminateds, self.truncateds, self.infos = (
                self.envs.step(actions, mask=mask)
            )

            if on_step:
                on_step(self)

            done = alive & (self.terminateds | self.truncateds)
            if not done.any():
                continue

            for i in np.where(done)[0]:
                yield int(i), ep_count
                ep_count += 1
                if episodes is not None and ep_count >= episodes:
                    return

            if mode == 'auto':
                seeds = [None] * self.num_envs
                if next_seed is not None:
                    base = ep_count - int(done.sum())
                    for rank, i in enumerate(np.where(done)[0]):
                        seeds[i] = next_seed + base + rank
                _, self.infos = self.envs.reset(
                    seed=seeds, options=options, mask=done
                )
                self.terminateds[done] = False
                self.truncateds[done] = False
                self.infos['_needs_flush'] = done
            elif mode == 'wait':
                alive[done] = False
                if not alive.any():
                    return

    def _get_actions(self) -> np.ndarray:
        return self.policy.get_action(self.infos)

    def _evaluate(self, episodes, seed, options, video, mode) -> dict:
        results = {
            'success_rate': 0.0,
            'episode_successes': np.zeros(episodes),
            'seeds': np.zeros(episodes, dtype=np.int64),
        }
        frames: dict[int, list] = defaultdict(list) if video else None

        def on_step(world):
            if frames is not None:
                for i in range(world.num_envs):
                    f = world.infos['pixels'][i]
                    frame = f[-1] if f.ndim > 3 else f
                    frames[i].append(np.asarray(frame).copy())

        def on_done(env_idx, ep_idx, world):
            results['episode_successes'][ep_idx] = world.terminateds[env_idx]
            results['seeds'][ep_idx] = world.envs.seeds[env_idx]
            if frames is not None:
                _save_video(
                    Path(video) / f'episode_{ep_idx}.mp4',
                    frames.pop(env_idx, []),
                )

        self._run(
            episodes=episodes,
            seed=seed,
            options=options,
            mode=mode,
            on_step=on_step,
            on_done=on_done,
        )

        results['success_rate'] = (
            float(results['episode_successes'].sum()) / episodes * 100.0
        )
        if frames:
            for env_idx, f in frames.items():
                _save_video(
                    Path(video) / f'episode_remaining_{env_idx}.mp4', f
                )
        return results

    def _evaluate_from_dataset(
        self,
        dataset,
        episodes_idx,
        start_steps,
        goal_offset,
        eval_budget,
        callables,
        video,
        mode,
        compute_prediction_mse: bool = False,
    ) -> dict:
        n = len(episodes_idx)
        assert n == self.num_envs

        init_state, goal_state = _extract_init_goal(
            dataset,
            episodes_idx,
            start_steps,
            goal_offset,
        )

        self.reset(seed=init_state.get('seed'))

        if callables:
            merged = {**init_state, **goal_state}
            for i in range(n):
                env_init = {k: v[i] for k, v in merged.items()}
                _apply_callables(
                    self.envs.envs[i].unwrapped, callables, env_init
                )

        shape_prefix = self.infos['pixels'].shape[:2]
        for src, dst_prefix in [(init_state, ''), (goal_state, '')]:
            for k, v in src.items():
                key = dst_prefix + k if dst_prefix else k
                if key in self.infos or key in goal_state:
                    self.infos[key] = np.broadcast_to(
                        v[:, None, ...], shape_prefix + v.shape[1:]
                    ).copy()

        goal_snapshot = {k: self.infos[k].copy() for k in goal_state}

        results = {
            'success_rate': 0.0,
            'episode_successes': np.zeros(n, dtype=bool),
            'seeds': init_state.get('seed'),
        }
        frames: dict[int, list] = defaultdict(list) if video else None

        def on_step(world):
            world.infos.update(deepcopy(goal_snapshot))
            results['episode_successes'] |= world.terminateds
            if frames is not None:
                for i in range(world.num_envs):
                    f = world.infos['pixels'][i]
                    frame = f[-1] if f.ndim > 3 else f
                    frames[i].append(np.asarray(frame).copy())

        self._run(max_steps=eval_budget, mode=mode, on_step=on_step)

        results['success_rate'] = (
            float(results['episode_successes'].sum()) / n * 100.0
        )
        if frames:
            Path(video).mkdir(parents=True, exist_ok=True)
            for env_idx, f in frames.items():
                _save_video(Path(video) / f'env_{env_idx}.mp4', f)

        if compute_prediction_mse:
            results['prediction_mse'] = self._compute_prediction_mse(
                dataset,
                episodes_idx=episodes_idx,
                start_steps=start_steps,
            )

        return results


def _save_video(path: Path, frames: list[np.ndarray], fps: int = 15) -> None:
    if not frames:
        return
    import imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    out = imageio.get_writer(str(path), fps=fps, codec='libx264')
    for f in frames:
        out.append_data(f)
    out.close()


def _extract_init_goal(dataset, episodes_idx, start_steps, goal_offset):
    ep_idx_arr = np.array(episodes_idx)
    start_arr = np.array(start_steps)
    data = dataset.load_chunk(
        ep_idx_arr, start_arr, start_arr + goal_offset + 1
    )

    init_lists: dict[str, list] = {}
    goal_lists: dict[str, list] = {}

    for ep in data:
        for col in dataset.column_names:
            if col.startswith('goal'):
                continue
            if col.startswith('pixels'):
                ep[col] = ep[col].permute(0, 2, 3, 1)
            val = ep[col]
            if not isinstance(val, (torch.Tensor, np.ndarray)):
                continue
            arr = val.numpy() if isinstance(val, torch.Tensor) else val
            init_lists.setdefault(col, []).append(arr[0])
            goal_lists.setdefault(col, []).append(arr[-1])

    init_state = {k: np.stack(v) for k, v in init_lists.items()}
    goal_state = {}
    for k, v in goal_lists.items():
        goal_state['goal' if k == 'pixels' else f'goal_{k}'] = np.stack(v)

    return init_state, goal_state


def _apply_callables(env, callables, init_state):
    for spec in callables:
        method = spec['method']
        if not hasattr(env, method):
            continue
        prepared = {}
        for name, data in spec.get('args', {}).items():
            if data.get('in_dataset', True):
                key = data.get('value')
                if key in init_state:
                    prepared[name] = deepcopy(init_state[key])
            else:
                prepared[name] = data.get('value')
        getattr(env, method)(**prepared)
