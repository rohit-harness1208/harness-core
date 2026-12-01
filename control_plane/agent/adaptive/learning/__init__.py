"""Learning and watching for the adaptive harness (off by default).

Skills (markdown knowledge, versioned and event-sourced beside tools), an async
learner that proposes skills from finished runs and promotes them through an
evidence-class gate, tool watchdogs with fault drills, and replay from the
event log. Design and decisions: ``adaptive/DESIGN.md`` ("Learning and
watching"). Nothing here runs unless ``AdaptiveServices.learning`` is set.
"""
