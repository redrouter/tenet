"""Settings shared by every test under tests/ and docker/.

Run torch with one thread. With more threads, MKL chooses kernels by CPU and
thread count: a float32 cached-versus-uncached comparison differed by 4.2e-05 on
AMD CI runners and passed on Intel. Changing the thread count inside one process,
as several fixtures do to keep work small, also left MKL's LU factorization
returning invalid pivots (AMD) or deadlocking (Intel). With one thread throughout,
those fixtures change nothing and the results no longer depend on the runner's
core count. The full suite took about as long on CI with one thread as with two.
"""

import torch

torch.set_num_threads(1)
