# Troubleshooting local provider timeouts

Use this page when LM Studio, llama.cpp, or Ollama shows **Offline** or **timeout** in the Admin UI, or when its models do not appear in the picker.

## Defaults and endpoints

| Provider | Settings key | Default base URL | Admin availability check | Model discovery |
|---|---|---|---|---|
| LM Studio | `LM_STUDIO_BASE_URL` | `http://localhost:1234/v1` | `GET /v1/models` | `GET /v1/models` |
| llama.cpp | `LLAMACPP_BASE_URL` | `http://localhost:8080/v1` | `GET /v1/models` | `GET /v1/models` |
| Ollama | `OLLAMA_BASE_URL` | `http://localhost:11434` | `GET /v1/models` | `GET /v1/models` |

Both checks call the same endpoint. Each one does `GET /models` on the provider's API base. For the default base URLs above, that API base ends in `/v1`, so both checks use `GET /v1/models`. For Ollama, FCC adds `/v1` to the root base URL itself.

The difference is the timeout that caps each check (see below). The availability check uses `LOCAL_PROBE_TIMEOUT`. Model discovery uses `LOCAL_DISCOVERY_TIMEOUT`. The Admin **Test** button refreshes the model list, so **Test** is a discovery check, not the availability check.

If the provider card shows a different base URL or probe path, trust the card. Change the examples below to match the card.

## The three timeouts

Local providers have three separate timeout rules. The general HTTP settings do not control all of them.

| Check | Timeout | Can you change it in Settings? |
|---|---|---|
| Admin availability check (provider card) | `LOCAL_PROBE_TIMEOUT`, 1.5 seconds by default | Yes |
| Local model discovery (model list), including Admin **Test** | `LOCAL_DISCOVERY_TIMEOUT`, 5 seconds total by default | Yes |
| Normal model requests | `HTTP_CONNECT_TIMEOUT` 30 s, `HTTP_READ_TIMEOUT` 120 s, `HTTP_WRITE_TIMEOUT` 30 s by default | Yes |

- The Admin availability check uses its own timeout, `LOCAL_PROBE_TIMEOUT`. Raising `HTTP_READ_TIMEOUT`, `HTTP_WRITE_TIMEOUT`, or `HTTP_CONNECT_TIMEOUT` does not change it. Raise `LOCAL_PROBE_TIMEOUT` (Admin UI: **Local Provider Check Timeout**) when a slow-starting server shows **Offline** on the provider card. The Admin **Test** button does not use this timeout.
- Model discovery for local providers has a total cap, `LOCAL_DISCOVERY_TIMEOUT`. Raising `HTTP_READ_TIMEOUT` does not raise this cap, and retries do not extend it. Raise `LOCAL_DISCOVERY_TIMEOUT` (Admin UI: **Local Provider Discovery Timeout**) when the model list times out. This cap also applies to Admin **Test**, because **Test** refreshes the model list through discovery.
- The general HTTP timeouts set the underlying client timeouts for normal requests and for discovery attempts. For local discovery, the `LOCAL_DISCOVERY_TIMEOUT` cap wins.

The latency on the provider card comes from the availability check, so it follows `LOCAL_PROBE_TIMEOUT`. It can be a little higher than that timeout. It includes connect time, and each phase gets the full timeout value. In one Windows test, a server that never answered took about 1.80 seconds via `localhost` but about 1.53 seconds via `127.0.0.1`; even a fast server took about 330 ms via `localhost`. Name resolution for `localhost` can add a few hundred milliseconds. If the card latency is slightly above the timeout, try `127.0.0.1` instead of `localhost` in the base URL.

## Test each provider yourself

Run the test from the same place as the FCC server process: the same machine, user account, and container if you use one. A test that works in your browser shell may still fail inside FCC's network place.

Use a limit longer than the FCC caps, for example 10 seconds:

```bash
# LM Studio
curl --max-time 10 http://localhost:1234/v1/models

# llama.cpp
curl --max-time 10 http://localhost:8080/v1/models

# Ollama (both checks use this endpoint with the default base URL)
curl --max-time 10 http://localhost:11434/v1/models
```

In PowerShell, use `curl.exe` with the same arguments.

Replace `localhost` and the port with the values from the provider card if you changed the base URL.

## What the result means

- **Fast HTTP 200 with `curl`, but Admin **Test** fails or times out:** **Test** refreshes the model list through discovery. The model list may take longer than `LOCAL_DISCOVERY_TIMEOUT`, or discovery may return an error. The server may still be loading a model or busy. Wait and click **Test** again, load the model in the local server first, or raise `LOCAL_DISCOVERY_TIMEOUT`. If the provider card instead shows **Offline** or a timeout near 1.5 seconds, that is the availability check: raise `LOCAL_PROBE_TIMEOUT`.
- **Fast connection refused:** nothing listens on that host and port. The server is stopped, the port is wrong, or `127.0.0.1` points to the wrong place (see containers below).
- **`curl` runs to the full time limit:** FCC's network place cannot reach that host and port, or the server is wedged and does not answer HTTP. Check the local server's own log and bind address.
- **HTTP error code (for example 404):** a server answers, but the base URL path is wrong. For LM Studio, keep the `/v1` suffix in the base URL. For llama.cpp and Ollama, FCC adds `/v1` if the base URL does not end with it. Do not add `/models` to the base URL: both checks add `/models` to the API base themselves.
- **Invalid URL:** the base URL must start with `http://` or `https://` and include the port if the server uses one.

## Docker and containers

This repository does not ship a container image at its root. If you package FCC yourself and run it in a container, the defaults above will not reach services on your host: inside a container, `localhost` and `127.0.0.1` mean the container itself.

1. First prove reachability from inside the container, for example with `docker exec` and the `curl` commands above.
2. If the host test works but the container test fails, set the provider base URL to an address that works inside the container. Common choices are `host.docker.internal` on Docker Desktop (Windows and macOS), a service name on the same container network, or a LAN address of the host.
3. Also make sure the local server accepts connections beyond its own loopback when FCC runs elsewhere. Check its bind address and your firewall rules.

## After discovery works

A successful model list proves only that the model-list endpoint answered. It does not prove that the model works well with a coding agent. Prefer a tool-capable model with enough context for the agent's system prompt and tool definitions.

If you start the local server after FCC starts, click **Refresh models** in Admin to add its models to the picker.

## Safety reminders

- Check cloud model pricing before you switch a provider to a cloud service. Some models use paid billing even when other models on the same provider are free.
- Do not share API keys or tokens in logs, screenshots, or issues. Remove them before you report a problem.
