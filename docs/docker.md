# Running in Docker

    docker build -t free-claude-code:local .
    docker compose up -d

The API listens on port 8082. Provider keys and settings are stored under `/data/.fcc/.env` (mount a volume on `/data`).

## Remote Admin UI

By default the Admin UI is reachable only from the machine that runs FCC. To use it from another device on your network set both:

    ADMIN_ALLOW_REMOTE=true
    ADMIN_PASSWORD=<long random password>

The browser then asks for HTTP Basic credentials: the user name is ignored, the password is `ADMIN_PASSWORD`. If `ADMIN_ALLOW_REMOTE` is true but `ADMIN_PASSWORD` is empty, remote access stays disabled (fail closed). Cross-site requests are rejected (the `Origin` header must match `Host`).

Security notes: the Admin UI shows and edits your provider API keys. HTTP Basic sends the password in clear text, so use it only on a trusted LAN or put a TLS reverse proxy in front. Never expose port 8082 to the internet.
