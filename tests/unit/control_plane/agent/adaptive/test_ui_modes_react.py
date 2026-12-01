"""A client that names react in its own ``ui_modes`` gets react, not html."""

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.ui.modes import effective_modes, mode_block, refusal


def design(modes):
    return DesignSystem.from_metadata(
        {"design_system": {"tokens": {"bg": "#fff"}, "ui_modes": modes}}
    )


def test_react_supersedes_html_when_the_client_chose_it():
    d = design(["html", "react"])
    assert effective_modes(d) == ("react",)
    assert "html" in refusal("html", effective_modes(d), d)


def test_a_client_that_only_allows_html_keeps_html():
    assert effective_modes(design(["html"])) == ("html",)


def test_the_deployment_default_is_left_as_configured():
    d = DesignSystem.from_metadata({"design_system": {"tokens": {"bg": "#fff"}}})
    assert effective_modes(d, ("html", "react")) == ("html", "react")


def test_the_prompt_offers_only_react_when_the_client_chose_it():
    d = design(["html", "react"])
    text = mode_block(d, effective_modes(d))
    assert "UI modes allowed for this client: react." in text
