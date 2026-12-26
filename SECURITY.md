# Security

Please report vulnerabilities privately through
[GitHub's report form](https://github.com/kdemirwarehouse/license-plate-detection/security/advisories/new),
not in a public issue. Only the latest release receives fixes.

The API has no authentication or rate limit. It is meant to run on a private network or behind a
reverse proxy that provides both. Uploads are limited to 12 MB and 40 megapixels.
