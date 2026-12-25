"""캐릭터 N명을 각각 독립된 신경망으로 두고 한꺼번에(배치) 학습한다.

random     : 배우지 않는 기준. 평균 음표 수만큼의 확률로 아무 건반이나 누른다.
supervised : 답을 낸 뒤 정답 건반을 보고 고친다.
rl         : 누른 건반마다 맞음(1)/틀림(0) 보상만 받는다. 놓친 건반은 알려주지 않으므로
             가끔 아무 건반이나 눌러 보며(탐험) 찾아야 한다. (문맥 밴딧, epsilon-greedy)
"""
import torch
import torch.nn.functional as F

from games import piano

METHODS = {"random": "무작위", "supervised": "지도학습", "rl": "강화학습"}
HIDDEN, BATCH, STEPS_PER_GEN = 64, 16, 50
LR = {"random": 0.0, "supervised": 1e-3, "rl": 1e-3}
EXPLORE_MIN, EXPLORE_DECAY = 0.02, 0.97


class Trainer:
    def __init__(self, method, characters, seed, device="cpu"):
        if method not in METHODS:
            raise ValueError(f"알 수 없는 학습 방식: {method}")
        self.method, self.n, self.seed, self.device = method, characters, seed, device
        self.rng = torch.Generator().manual_seed(seed)
        self.train_set, self.eval_set = piano.problem_sets()
        self.press_rate = self.train_set.mean().item()
        self.train_set = self.train_set.to(device)

        def init(*shape, scale):
            w = torch.randn(*shape, generator=self.rng) * scale
            return w.to(device).requires_grad_()

        self.params = [
            init(characters, piano.OBS, HIDDEN, scale=piano.OBS ** -0.5),
            init(characters, 1, HIDDEN, scale=0.0),
            init(characters, HIDDEN, piano.KEYS, scale=0.1 * HIDDEN ** -0.5),
            init(characters, 1, piano.KEYS, scale=0.0),
        ]
        with torch.no_grad():  # 처음에는 무작위 기준과 같은 빈도로 누르게 한다
            self.params[3] += torch.logit(torch.tensor(self.press_rate)).item()
        self.opt = torch.optim.Adam(self.params, lr=LR[method])
        self.gen = 0
        self.step_in_gen = 0
        self.counts = torch.zeros(characters, len(piano.FIELDS), device=device)
        self.last = None  # 화면 표시용: 캐릭터별 마지막 문제의 (정답, 누른 건반)

    def _logits(self, obs):
        w1, b1, w2, b2 = self.params
        return torch.baddbmm(b2, torch.relu(torch.baddbmm(b1, obs, w1)), w2)

    def step(self):
        """문제 BATCH개를 풀고, 채점하고, 갱신한다. 채점은 항상 갱신 전 답으로 한다."""
        idx = torch.randint(len(self.train_set), (self.n, BATCH), generator=self.rng)
        targets = self.train_set[idx.to(self.device)]
        if self.method == "random":
            pressed = (self._rand(targets.shape, self.rng) < self.press_rate).float()
        else:
            logits = self._logits(piano.observe(targets, self.rng))
            pressed = (logits.detach() > 0).float()
            if self.method == "supervised":
                loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").sum(-1)
            else:
                explore = max(EXPLORE_MIN, self.press_rate * EXPLORE_DECAY ** self.gen)
                pressed = ((pressed > 0) | (self._rand(targets.shape, self.rng) < explore)).float()
                loss = F.binary_cross_entropy_with_logits(logits, targets * pressed, reduction="none")
                loss = (loss * pressed).sum(-1)  # 누르지 않은 건반은 학습하지 않는다
            self.opt.zero_grad()
            loss.mean(1).sum().backward()  # 캐릭터끼리 기울기가 섞이지 않는다
            self.opt.step()
        self.counts += piano.grade(targets, pressed).sum(1)
        self.last = (targets[:, -1], pressed[:, -1])
        self.step_in_gen += 1

    def _rand(self, shape, rng):
        """난수는 항상 CPU에서 뽑아 CPU와 GPU가 같은 문제·잡음·탐험을 쓰게 한다."""
        return torch.rand(shape, generator=rng).to(self.device)

    @torch.no_grad()
    def answer(self, problems, noise_seed):
        """학습 없이 문제를 풀고 문제별 채점 결과 [캐릭터, 문제, FIELDS]와 누른 건반을 돌려준다."""
        rng = torch.Generator().manual_seed(noise_seed)
        targets = problems.to(self.device).expand(self.n, -1, -1)
        if self.method == "random":
            pressed = (self._rand(targets.shape, rng) < self.press_rate).float()
        else:
            pressed = (self._logits(piano.observe(targets, rng)) > 0).float()
        return piano.grade(targets, pressed).cpu(), pressed.cpu()

    @property
    def noise_seed(self):
        return self.seed + 1_000_003

    def evaluate(self):
        """학습에 쓰지 않는 평가 세트. 매번 같은 문제, 같은 잡음으로 잰다."""
        return self.answer(self.eval_set, self.noise_seed)[0].sum(1)

    def state(self):
        return {
            "method": self.method, "n": self.n, "seed": self.seed, "gen": self.gen,
            "step_in_gen": self.step_in_gen, "counts": self.counts.cpu(), "rng": self.rng.get_state(),
            "params": [p.detach().cpu() for p in self.params], "opt": self.opt.state_dict(),
        }

    @classmethod
    def from_state(cls, s, device="cpu"):
        t = cls(s["method"], s["n"], s["seed"], device)
        with torch.no_grad():
            for p, saved in zip(t.params, s["params"]):
                p.copy_(saved)
        t.opt.load_state_dict(s["opt"])
        t.rng.set_state(s["rng"])
        t.gen, t.step_in_gen, t.counts = s["gen"], s["step_in_gen"], s["counts"].to(device, copy=True)
        return t
