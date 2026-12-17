# Remote generators

`HTTPGenerator` runs an Xopt generator on a separate server process. The
server holds the generator and does its work (model training, acquisition
optimization). The client runs the evaluator, keeps `X.data` and sends each new
result to the server. Client and server can share a machine or run on
different hosts, such as a workstation and a GPU node.

## Supported generators

Bayesian generators such as upper confidence bound, expected improvement and
BAX run remotely. Wrapping raises `ValueError` for the Nelder-Mead, scipy,
extremum seeking, RCDS and NSGA-II generators, for Bayesian generators with a
`custom_objective`, and for multi-fidelity generators with a custom
`cost_function`. A multi-fidelity generator with the default cost
function wraps, but the server fails to build it when the session is created.

## Installation and startup

Install the `remote` extra on both the client and the server, from the Xopt
repository root:

```bash
python -m pip install -e ".[remote]"
```

Start the server with a token. It refuses to start without one.

```bash
export XOPT_HTTP_GENERATOR_TOKEN="<a long random string>"
python -m uvicorn xopt.generators.remote.server:app --host 127.0.0.1 --port 8002
```

For `CloudpickleHTTPGenerator` (see [Scripts and notebooks](#scripts-and-notebooks)),
use `xopt.generators.remote.cloudpickle_server:app` in the same command. That
server also accepts `HTTPGenerator` clients. The client sends the same token
as `api_key`.

Anyone with the token can run code on the server, because the server unpickles
PyTorch modules from the client's configuration (and the cloudpickle server
unpickles whole objects). The client also unpickles what the server returns.
Share the token only with trusted peers, keep the server bound to `127.0.0.1`
and reach a remote host through an SSH tunnel
(`ssh -L 8002:127.0.0.1:8002 server-host`), so the client still connects to
`127.0.0.1`.

## Existing optimization

Given an existing UCB `generator` and `evaluator`, wrap the generator and
build Xopt as usual:

```python
import os

from xopt import Xopt
from xopt.generators.remote.http import HTTPGenerator

remote_generator = HTTPGenerator(
    generator=generator,
    base_url="http://127.0.0.1:8002",
    api_key=os.environ["XOPT_HTTP_GENERATOR_TOKEN"],
)
X = Xopt(generator=remote_generator, evaluator=evaluator)
X.random_evaluate(3)
X.step()
print(X.data)
```

The client opens a session on the server at its first request, here
`X.random_evaluate(3)`, and sends the generator's configuration and data.
Xopt copies the generator it is given, so later calls go through
`X.generator`, not `remote_generator`. The notebook
[`http_generator_ucb.ipynb`](http_generator_ucb.ipynb) has the complete setup.

## Session state

`snapshot = X.generator.pull()` fetches the server's generator, including the
fitted model, and returns it as a local generator of the wrapped class. It is
also stored as `X.generator.generator`. Methods such as
`snapshot.visualize_model()` run on the client.

To change a setting mid-run, pull, edit the snapshot (`snapshot.beta = 0.5`)
and call `X.generator.push()`, which sends the snapshot's configuration. The
server keeps its data, drops the fitted model and retrains on the next step.
The configuration includes optimizer state such as a TuRBO trust region, so
`push()` warns when a step ran after the last pull or push. An edit that is
not pushed changes nothing on the server. The next step warns once that the
copy changed, and the next pull replaces the copy and drops the edit.

`X.generator.finalize()` deletes the session on the server. `X.run()` calls it
when the stopping condition is met. A request after `finalize()` opens a new
session with the client's data.

Sessions live in server memory, so a server restart deletes them. On the next
request the client warns and creates a new session from all of its data and
the configuration of the last `pull()` or `push()` (the pull before a dump
counts), including the optimizer state at that point. The fitted model is
retrained on the next step. Edits made after that pull or push are not sent,
and state the server built up since is lost. With no pull or push yet, the
new session is built from the client's local configuration, including any
edit made to it. `recover_session=False` raises `XoptError` instead.

Some calls send requests that are not obvious from the code:

- Reading an attribute that only the wrapped generator has, such as
  `X.generator.visualize_model()` or `X.generator.model`, pulls the full state
  first when a session is open. The copy is reused until the next step or new
  data.
- `X.dump()` pulls before it writes, and so does the automatic dump after each
  batch of evaluations when `xopt_dump_file` is set. If the pull fails or
  takes longer than `dump_pull_timeout` (10 s by default), the dump is written
  from the last pulled copy with a warning. `pull_on_dump=False` turns the
  pull off.
- Loading a dump that contains data opens a session and sends the data while
  Xopt is validated, so the server has to be running. Dumps never contain
  `api_key`, so add the token to the config before loading, or the load fails
  with a `401`:

```python
import os

import yaml
from xopt import Xopt

config = yaml.safe_load(open("dump.yaml"))
config["generator"]["api_key"] = os.environ["XOPT_HTTP_GENERATOR_TOKEN"]
X = Xopt.from_dict(config)
```

## Scripts and notebooks

The same client code runs in a script and in a notebook. The differences are
in the environment, in how a run ends and in where classes are defined.

A script sees the environment of the shell that starts it. A Jupyter kernel
gets the environment of the Jupyter server that started it, so a token
exported in a terminal after Jupyter started doesn't reach the kernel, even
after a kernel restart. Export it before launching Jupyter, or set
`os.environ["XOPT_HTTP_GENERATOR_TOKEN"]` in a cell before creating the
generator.

Only `X.run()` reaching its stopping condition and an explicit `finalize()`
free the session. An exception or a Ctrl-C (a kernel interrupt) during
`X.run()`, a loop of `X.step()` calls, the end of a script, a kernel restart
and re-running the cell that builds `X` all leave the session on the server
until it restarts. Sessions don't expire. Once `XOPT_HTTP_MAX_SESSIONS`
(default 64) are open, creating another fails with a `503`. A script with its
own `X.step()` loop can call `X.generator.finalize()` in a `finally` block. In
a notebook, call it before re-running the cell that builds `X`.

`HTTPGenerator` sends the configuration, and the server rebuilds the generator
from its own registry. PyTorch modules in it, such as a custom prior mean, are
loaded by import path. A class defined in a notebook cell or in the running
script lives in `__main__`, which the server can't import, so session creation
fails with `Can't get attribute`. For those classes, use
`CloudpickleHTTPGenerator` from `xopt.generators.remote.cloudpickle` with the
cloudpickle server. It sends the generator object together with the class
definitions. Classes imported from a module are still sent by import path, so
that module has to be installed on both sides. `push()` on
`CloudpickleHTTPGenerator` raises `NotImplementedError`. To change a setting,
call `finalize()` and create a new generator.
