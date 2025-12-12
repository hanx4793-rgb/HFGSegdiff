import torch
import torch.nn.functional as F

def linear_beta_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, timesteps)

# ---- Forward diffusion -------------------------------------------------------

class ForwardProcess:
    def __init__(self, forward_schedule):
        self.forward_schedule = forward_schedule

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        ex = self.forward_schedule.extract(t, x_start.shape)
        return (
            ex["sqrt_alphas_cumprod"] * x_start +
            ex["sqrt_one_minus_alphas_cumprod"] * noise
        )


# ---- Precompute diffusion schedule -------------------------------------------

class ForwardSchedule:
    def __init__(self, timesteps, beta_start=0.0001, beta_end=0.02, mode="linear"):
        self.timesteps = timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.mode = mode.lower()
        self.calc_vars()

    def _get_scheduler(self):
        return {
            "linear": linear_beta_schedule,
        }[self.mode]

    def calc_vars(self):
        scheduler = self._get_scheduler()
        self.betas = scheduler(self.timesteps, self.beta_start, self.beta_end)

        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        self.posterior_variance = (
            self.betas * (1 - self.alphas_cumprod_prev) / (1 - self.alphas_cumprod)
        )

    # ---- utilities ----

    def _extract(self, arr, t, x_shape):
        out = arr.gather(-1, t.cpu())
        return out.reshape(t.size(0), *([1] * (len(x_shape) - 1))).to(t.device)

    def extract(self, t, x_shape):
        return {
            "betas": self._extract(self.betas, t, x_shape),
            "sqrt_alphas_cumprod": self._extract(self.sqrt_alphas_cumprod, t, x_shape),
            "sqrt_one_minus_alphas_cumprod": self._extract(
                self.sqrt_one_minus_alphas_cumprod, t, x_shape
            ),
            "sqrt_recip_alphas": self._extract(self.sqrt_recip_alphas, t, x_shape),
            "posterior_variance": self._extract(self.posterior_variance, t, x_shape),
        }
