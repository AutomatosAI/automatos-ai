"""Sign in to the enterprise test install as its first admin and switch a module on.

enterprise.sh runs this inside the API's pod, where the install's public address resolves to the
gateway and the image carries httpx. It goes the way a person does: the sign-in form at Keycloak,
then the same calls the Settings page makes, with the session cookie and its CSRF header. So it is
also the test that sign-in works.

The one argument is the certificate authority to trust. Input, one JSON object on stdin: ``app``
(the public address), ``username``, ``password``, and ``package`` (the module's published package
file) or null to only sign in. Output, one JSON object on stdout: ``{"signed_in": true}``, and for a
module its ``id``, ``version`` and ``key`` (the module's key, shown this once). Everything else goes
to stderr. TEST ONLY.
"""
from __future__ import annotations

import html
import json
import re
import ssl
import sys
from typing import Any, Dict, Optional

import httpx

FORM_ACTION = re.compile(r'<form[^>]*id="kc-form-login"[^>]*action="([^"]+)"|<form[^>]*action="([^"]+)"[^>]*id="kc-form-login"')
CSRF_HEADER = "X-Automatos-CSRF"
TIMEOUT_SECONDS = 60


class Refused(RuntimeError):
    """A step was answered with something other than what the next one needs."""


def expect(answer: httpx.Response, status: int, step: str) -> httpx.Response:
    """The answer, or ``Refused`` naming the step, the status and the start of the body."""
    if answer.status_code != status:
        raise Refused(f"{step}: {answer.status_code}, not {status}: {answer.text[:500]}")
    return answer


def sign_in(browser: httpx.Client, given: Dict[str, Any]) -> None:
    """Through Keycloak's form and back, leaving the session cookie in ``browser``."""
    start = expect(browser.get(f"{given['app']}/api/v1/auth/oidc/start", params={"return_to": "/settings"}),
                   303, "start sign-in")
    page = expect(browser.get(start.headers["location"]), 200, "open Keycloak's form")
    form = FORM_ACTION.search(page.text)
    if form is None:
        raise Refused("Keycloak showed no sign-in form")
    credentials = {"username": given["username"], "password": given["password"], "credentialId": ""}
    sent = expect(browser.post(html.unescape(form.group(1) or form.group(2)), data=credentials),
                  302, "send the form (a 200 is Keycloak refusing the password)")
    back = expect(browser.get(sent.headers["location"]), 303, "come back to Automatos")
    if "error=" in back.headers["location"]:
        raise Refused(f"Automatos refused the sign-in: {back.headers['location']}")


def switch_on(browser: httpx.Client, app: str, package: Dict[str, Any]) -> Dict[str, Any]:
    """Add the package, switch the module on, and return its id, version and key.

    A module already on mints no key when it is switched on again, so its key is rotated.
    """
    module_id = package["manifest"]["module"]["id"]
    address = f"{app}/api/modules/{module_id}"
    row = expect(browser.put(f"{address}/package", json={**package, "services_confirmed": True}),
                 200, "add the package").json()
    scopes = package["manifest"]["module"].get("scopes", [])
    switched = expect(browser.post(f"{address}/on", json={"scopes": scopes}), 200, "switch it on").json()
    key: Optional[Dict[str, Any]] = switched["key"]
    if key is None:
        key = expect(browser.post(f"{address}/key/rotate"), 200, "rotate its key").json()["key"]
    return {"id": module_id, "version": row.get("version"), "key": key["secret"]}


def main() -> int:
    given = json.load(sys.stdin)
    trust = ssl.create_default_context(cafile=sys.argv[1])
    headers = {"Origin": given["app"], CSRF_HEADER: "1"}
    try:
        with httpx.Client(verify=trust, timeout=TIMEOUT_SECONDS, trust_env=False) as browser:
            sign_in(browser, given)
            browser.headers.update(headers)
            done = switch_on(browser, given["app"], given["package"]) if given.get("package") else {}
    except (Refused, httpx.HTTPError) as error:
        sys.stderr.write(f"{type(error).__name__}: {error}\n")
        return 1
    json.dump({"signed_in": True, **done}, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
