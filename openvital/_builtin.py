"""The built-in filters run in the Rust core (the extension module ``openvital._core``).

A filter module in ``openvital/filters`` is two lines:

    from openvital._builtin import bind
    cfg, run = bind(__name__)

``cfg`` and ``run(inp, opt, cfg)`` are what they always were, so the filter server
(``python -m openvital``), vitaldb's ``run_filter`` and direct callers work unchanged.
The same core is the standalone server ``openvital`` (openvital.exe), which needs no Python.

What a filter carries from one call to the next lives in the caller's ``cfg['state']``
(see ``openvital.StateStore``), as a ``Session`` of the core.
"""
import json

try:
    from . import _core
except ImportError as e:  # a source checkout without the built extension
    raise ImportError(
        'openvital._core (the Rust core of the built-in filters) is not built. '
        'Install a released wheel (`pip install openvital`), or build it from a checkout with '
        '`pip install maturin && maturin develop --release`.') from e

_CFGS = {c['modname']: c for c in json.loads(_core.filter_list())}


def bind(modname):
    """(cfg, run) of the built-in filter `modname` (a module name: its last part is used)."""
    modname = modname.rsplit('.', 1)[-1]
    default = _CFGS[modname]
    shared = None if _core.is_stateful(modname) else _core.Session(modname)

    def run(inp, opt, cfg):
        if shared is not None:
            sess = shared
        else:
            st = cfg.setdefault('state', {})
            sess = st.get('_session')
            if sess is None:
                sess = st['_session'] = _core.Session(modname)
        return json.loads(sess.run(inp, opt, cfg.get('interval', default['interval']),
                                   cfg.get('overlap', default['overlap'])))

    run.__doc__ = f"{default['name']}: {default['desc']}"
    return {k: v for k, v in default.items() if k != 'modname'}, run
