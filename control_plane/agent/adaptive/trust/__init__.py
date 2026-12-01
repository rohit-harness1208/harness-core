"""The trust layer: approvals, the draft sandbox's mediator, the credential
broker, on-behalf-of identity and write outcomes. Everything here is behind
capabilities that are off by default (``adaptive_trust`` in the settings).

Modules import each other directly; this package file stays empty on purpose so
that ``forge`` can import ``trust.ports`` without pulling the adapters in.
"""
