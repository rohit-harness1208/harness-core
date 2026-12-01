"""The pack conformance suite: one contract, run against any pack.

The suite (``suite.py``) checks what every client pack owes the core: a valid
config, extensions that register without duplicates, starter tools that pass
the gate, a prompt that renders, no imports beyond ``control_plane.sdk``, and
no client name in core. ``plugin.py`` is the pytest plugin that finds the packs.

In this repo it runs on every pack under ``clients/`` (and any installed pack
declaring the ``control_plane.client_packs`` entry point)::

    cd src && uv run pytest ../tests/unit/conformance

A delivery repo keeps its pack outside this repo and runs the same suite on it,
from its own checkout, with this core installed::

    pytest -p control_plane.sdk.conformance.plugin \\
        --pyargs control_plane.sdk.conformance.suite --pack ./acme_pack

``--pack`` takes a folder (the pack's package, with ``config.yaml``), the name
of an installed pack, or a name under ``clients/``; repeat it for several.
Nothing in the suite imports pytest at package import, so importing
``control_plane.sdk.conformance`` is cheap.
"""
