"""The conformance suite against the local IdP, in four client profiles: shared
secret with Bearer tokens in process; private_key_jwt with DPoP in process;
private_key_jwt with DPoP and a REQUIRED server nonce over real loopback HTTP;
secret with DPoP over loopback."""

import pytest
from obo_conformance import OboAdapterConformance
from obo_world import build_idp_env

PROFILES = {
    "secret-bearer-inproc": dict(auth="secret", dpop=False),
    "jwt-dpop-inproc": dict(auth="jwt", dpop=True),
    "jwt-dpop-nonce-loopback": dict(auth="jwt", dpop=True, nonce=True, loopback=True),
    "secret-dpop-loopback": dict(auth="secret", dpop=True, loopback=True),
}


@pytest.fixture(params=sorted(PROFILES))
async def env(request):
    environment = await build_idp_env(**PROFILES[request.param])
    yield environment
    await environment.stop()


class TestLocalIdpConformance(OboAdapterConformance):
    pass
