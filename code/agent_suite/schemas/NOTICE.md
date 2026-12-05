# Schema provenance

The JSON Schema files in this directory are unmodified copies of the request and result
contracts from `package/schemas/` in the open-source
[tpu-agent-suite](https://github.com/google-pytorch/tpu-agent-suite) (v0.7.0), licensed under the
Apache License, Version 2.0. They are vendored here only so `tests/test_agent_suite_workflow.py`
can validate the walkthrough payloads in `../requests/` without cloning the suite.
If the suite changes its contracts, refresh these files from upstream.
