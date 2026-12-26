"""Bundled official Sigstore Fulcio public-good root and intermediate CA certificates (PRD-321 US-301).

Fetched from ``https://fulcio.sigstore.dev/api/v2/trustBundle``.
Used as the default trust anchor for GitHub Artifact Attestations Sigstore bundles so
verification works offline with zero external network calls at verification time.
"""

from __future__ import annotations

from typing import Tuple

# CN=sigstore, O=sigstore.dev (valid 2021-10-07 to 2031-10-05)
SIGSTORE_FULCIO_ROOT_V1_PEM = (
    b"-----BEGIN CERTIFICATE-----\n"
    b"MIIB9zCCAXygAwIBAgIUALZNAPFdxHPwjeDloDwyYChAO/4wCgYIKoZIzj0EAwMw\n"
    b"KjEVMBMGA1UEChMMc2lnc3RvcmUuZGV2MREwDwYDVQQDEwhzaWdzdG9yZTAeFw0y\n"
    b"MTEwMDcxMzU2NTlaFw0zMTEwMDUxMzU2NThaMCoxFTATBgNVBAoTDHNpZ3N0b3Jl\n"
    b"LmRldjERMA8GA1UEAxMIc2lnc3RvcmUwdjAQBgcqhkjOPQIBBgUrgQQAIgNiAAT7\n"
    b"XeFT4rb3PQGwS4IajtLk3/OlnpgangaBclYpsYBr5i+4ynB07ceb3LP0OIOZdxex\n"
    b"X69c5iVuyJRQ+Hz05yi+UF3uBWAlHpiS5sh0+H2GHE7SXrk1EC5m1Tr19L9gg92j\n"
    b"YzBhMA4GA1UdDwEB/wQEAwIBBjAPBgNVHRMBAf8EBTADAQH/MB0GA1UdDgQWBBRY\n"
    b"wB5fkUWlZql6zJChkyLQKsXF+jAfBgNVHSMEGDAWgBRYwB5fkUWlZql6zJChkyLQ\n"
    b"KsXF+jAKBggqhkjOPQQDAwNpADBmAjEAj1nHeXZp+13NWBNa+EDsDP8G1WWg1tCM\n"
    b"WP/WHPqpaVo0jhsweNFZgSs0eE7wYI4qAjEA2WB9ot98sIkoF3vZYdd3/VtWB5b9\n"
    b"TNMea7Ix/stJ5TfcLLeABLE4BNJOsQ4vnBHJ\n"
    b"-----END CERTIFICATE-----\n"
)

# CN=sigstore-intermediate, O=sigstore.dev (issued by SIGSTORE_FULCIO_ROOT_V1_PEM)
SIGSTORE_FULCIO_INTERMEDIATE_V1_PEM = (
    b"-----BEGIN CERTIFICATE-----\n"
    b"MIICGjCCAaGgAwIBAgIUALnViVfnU0brJasmRkHrn/UnfaQwCgYIKoZIzj0EAwMw\n"
    b"KjEVMBMGA1UEChMMc2lnc3RvcmUuZGV2MREwDwYDVQQDEwhzaWdzdG9yZTAeFw0y\n"
    b"MjA0MTMyMDA2MTVaFw0zMTEwMDUxMzU2NThaMDcxFTATBgNVBAoTDHNpZ3N0b3Jl\n"
    b"LmRldjEeMBwGA1UEAxMVc2lnc3RvcmUtaW50ZXJtZWRpYXRlMHYwEAYHKoZIzj0C\n"
    b"AQYFK4EEACIDYgAE8RVS/ysH+NOvuDZyPIZtilgUF9NlarYpAd9HP1vBBH1U5CV7\n"
    b"7LSS7s0ZiH4nE7Hv7ptS6LvvR/STk798LVgMzLlJ4HeIfF3tHSaexLcYpSASr1kS\n"
    b"0N/RgBJz/9jWCiXno3sweTAOBgNVHQ8BAf8EBAMCAQYwEwYDVR0lBAwwCgYIKwYB\n"
    b"BQUHAwMwEgYDVR0TAQH/BAgwBgEB/wIBADAdBgNVHQ4EFgQU39Ppz1YkEZb5qNjp\n"
    b"KFWixi4YZD8wHwYDVR0jBBgwFoAUWMAeX5FFpWapesyQoZMi0CrFxfowCgYIKoZI\n"
    b"zj0EAwMDZwAwZAIwPCsQK4DYiZYDPIaDi5HFKnfxXx6ASSVmERfsynYBiX2X6SJR\n"
    b"nZU84/9DZdnFvvxmAjBOt6QpBlc4J/0DxvkTCqpclvziL6BCCPnjdlIB3Pu3BxsP\n"
    b"mygUY7Ii2zbdCdliiow=\n"
    b"-----END CERTIFICATE-----\n"
)

DEFAULT_FULCIO_ROOT_PEMS: Tuple[bytes, ...] = (SIGSTORE_FULCIO_ROOT_V1_PEM,)
DEFAULT_FULCIO_INTERMEDIATE_PEMS: Tuple[bytes, ...] = (SIGSTORE_FULCIO_INTERMEDIATE_V1_PEM,)
