# Observed failures and workarounds

| Symptom | Cause/workaround |
|---|---|
| CUDA out of memory | Use the tested batch-one 1024 input/2048 KV engine; stop unrelated inference and avoid loading multiple models. |
| pip editable install fails | On the tested source the build backend did not provide build_editable; install documented server extra dependencies directly in an isolated system-site-packages venv. |
| UNKNOWN-0.0.0 wheel / missing server extra | Package metadata did not expose the extra. Do not treat this as successful server dependency installation. |
| Could not import _edgellm_runtime | The custom CMake build is build-orin, not build. Set EDGELLM_PYBIND_DIR to its pybind directory. |
| Port 8000 already in use | Confirm the previous SSH tunnel and server PID, stop only that service, and free the Mac tunnel port. |
| Open WebUI downloads all-MiniLM-L6-v2 | Use offline mode and disable document retrieval for basic text/image chats. |
| transformers is required for tool-aware chat templates | Disable Builtin Tools and terminal/memory features; avoid tool calls. |
| Unsupported content type: image_url | The local Python server handles image paths, not OpenAI Base64 image blocks. Apply the vision patch. |
| Provider returned an error on a full screenshot | Actual log: visual token count 4032 > maxHW 2048. Apply automatic resize patch and test with a short prompt. |
| Failure to load optional Action Engine | The tested VLM needs LLM and visual bundles, not optional Action Engine; check that the actual visual runner initialized. |

A successful `GET /v1/models` means the service is reachable, not that generation works. Verify `POST /v1/chat/completions`, both text and vision, and check the loaded shared library path.

The server and front end are loopback-only. The service is a single-user engineering demo, not a hardened internet-facing system.
