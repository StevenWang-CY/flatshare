# `make help` lists the targets. Nothing here needs a GPU.
#
# Each Python package is tested in an environment of its own, since their dependencies exclude one another: a vLLM
# checkout, AIPerf, LiveKit.

RUFF := uvx ruff@0.17.1
# A literal '#': make before 4.3, macOS's 3.81 among them, reads one inside a function call as a comment.
HASH := \#
VLLM_REF := v0.32.0
VLLM_SRC ?= $(HOME)/.cache/flatshare/vllm-$(VLLM_REF)
RESULTS := benchmarks/results
PY_PACKAGES := $(filter-out python/flatshare_vllm,$(patsubst %/pyproject.toml,%,$(wildcard python/*/pyproject.toml)))
PY_SOURCES := python crates/flatshare-sim/scripts $(sort $(wildcard benchmarks/e2/*.py benchmarks/a100/*.py \
  benchmarks/*.py deploy/*.py \
  deploy/a100/*.py deploy/container/*.py deploy/portable/*.py deploy/phastform/variants/*/*.py) \
  $(shell grep -ls '^$(HASH)!.*python' deploy/bin/*))

.PHONY: help
help: ## Show this list
	@awk -F ':.*## ' '/^[a-z0-9-]+:.*## / {printf "  %-22s %s\n", $$1, $$2}' $(firstword $(MAKEFILE_LIST))

# Checks ---------------------------------------------------------------------------------------------------------------

.PHONY: check lint lint-rust lint-python fmt test test-rust test-vllm test-python
check: lint test ## Every lint and unit test

lint: lint-rust lint-python ## rustfmt, clippy and ruff

lint-rust:
	cargo fmt --all -- --check
	cargo clippy --all-targets --locked -- -D warnings

lint-python:
	$(RUFF) check $(PY_SOURCES)
	$(RUFF) format --check $(PY_SOURCES)

fmt: ## Format the code and apply ruff's fixes
	cargo fmt --all
	$(RUFF) check --fix $(PY_SOURCES)
	$(RUFF) format $(PY_SOURCES)

test: test-rust test-vllm test-python ## The Rust tests, the scheduler's build and each Python package

test-rust:
	cargo test --locked

$(VLLM_SRC):
	git -c advice.detachedHead=false clone -q --depth 1 --branch $(VLLM_REF) --filter=blob:none --sparse https://github.com/vllm-project/vllm $@
	git -C $@ sparse-checkout set vllm

test-vllm: $(VLLM_SRC)
	cd python/flatshare_vllm && VLLM_SRC=$(VLLM_SRC) VLLM_REF=$(VLLM_REF) uv run -q --extra test pytest -q

test-python:
	@for pkg in $(PY_PACKAGES); do \
	  echo "== $$pkg"; (cd $$pkg && uv run -q --extra test pytest -q -m "not integration") || exit 1; \
	done

# The scheduler on vLLM's own, on a CPU --------------------------------------------------------------------------------
#
# TORCH_PYTHON is an absolute path to a Python with CPU torch and vLLM's dependencies at VLLM_REF (v0.32.0 or v0.33.0).

CPU_REF := $(if $(filter v0.32.0,$(VLLM_REF)),,-$(VLLM_REF))
CPU_REQUIREMENTS ?= python/flatshare_vllm/requirements-cpu$(CPU_REF).txt
CPU_ENV ?= build/cpu-env$(CPU_REF)
ON_CPU = cd python/flatshare_vllm && VLLM_TARGET_DEVICE=cpu VLLM_REF=$(VLLM_REF) PYTHONPATH=$(VLLM_SRC)
# Without one of these imports pytest would skip a suite instead of failing it.
CPU_READY = test -n "$(TORCH_PYTHON)" || { echo "TORCH_PYTHON=<absolute path to a Python with torch and vLLM $(VLLM_REF)'s dependencies>" >&2; exit 2; }; \
  $(ON_CPU) $(TORCH_PYTHON) -c 'import pytest, torch, vllm.v1.core.sched.scheduler'

.PHONY: test-make-room test-trace test-make-room-ci perf-make-room compat-upstream
test-make-room: $(VLLM_SRC) ## The scheduler's behavior, with TORCH_PYTHON
	@$(CPU_READY)
	$(ON_CPU) $(TORCH_PYTHON) -m pytest -q -p no:cacheprovider tests/test_make_room.py tests/test_perf_schedule.py \
	  tests/test_gateway_caps.py tests/test_serve.py tests/test_queue.py tests/test_copy.py

TRACE_SEEDS ?= 20
test-trace: $(VLLM_SRC) ## Its schedules against the pull requests', with TORCH_PYTHON
	@$(CPU_READY)
	$(ON_CPU) TRACE_SEEDS=$(TRACE_SEEDS) $(TORCH_PYTHON) -m pytest -q -p no:cacheprovider tests/test_trace.py

$(CPU_ENV)/synced: $(CPU_REQUIREMENTS)
	uv venv -q --allow-existing --python 3.12 $(CPU_ENV)
	uv pip sync -q --python $(CPU_ENV)/bin/python --torch-backend cpu $<
	@touch $@

test-make-room-ci: $(CPU_ENV)/synced ## Both, in the pinned environment (Linux x86-64)
	FLATSHARE_NO_SKIPS=1 $(MAKE) --no-print-directory test-make-room test-trace TORCH_PYTHON=$(abspath $(CPU_ENV))/bin/python

# A baseline holds for one kind of CPU. UPDATE=1 measures a new one into PERF_BASELINE.
PERF_BASELINE ?= benchmarks/perf/make-room-schedule.json
perf-make-room: $(VLLM_SRC) ## What the patches cost a scheduling call, with TORCH_PYTHON
	@$(CPU_READY)
	$(ON_CPU) $(TORCH_PYTHON) tests/perf_schedule.py $(abspath $(PERF_BASELINE)) $(if $(filter 1,$(UPDATE)),--write)

VLLM_UPSTREAM ?= $(HOME)/.cache/flatshare/vllm-upstream
GIT ?= git
compat-upstream: ## Whether the pull requests still merge into vLLM's main (git 2.38)
	uv run -q --no-project --python 3.12 python python/flatshare_vllm/scripts/compat_upstream.py --clone $(VLLM_UPSTREAM) \
	  --git $(GIT) $(if $(TORCH_PYTHON),--python $(TORCH_PYTHON))

# Generated files, each held to its source by a test -------------------------------------------------------------------

.PHONY: figures tables profiles schema metrics gateway-fixtures check-rules
figures: ## Draw the documents' figures from the records
	cd python/flatshare_bench && uv run -q python -m flatshare_bench.figures $(abspath docs)

tables: ## Print the documents' tables from the records
	@cd python/flatshare_bench && uv run -q python -m flatshare_bench.figures.tables

profiles: ## Check the hosts' files against their hardware profile (UPDATE=1 writes them)
	uv run -q --no-project --python 3.12 python deploy/profile.py $(if $(UPDATE),update,check) rtx-5060-ti
	uv run -q --no-project --python 3.12 python deploy/profile.py $(if $(UPDATE),update,check) rtx-5060-ti-serve

schema: ## Write the wire types' JSON Schemas
	cargo run -q -p flatshare-proto --bin flatshare-proto-schema

metrics: ## Write the gateway's metrics.txt and metrics-nodes.txt
	FLATSHARE_GATEWAY_WRITE_METRICS=1 cargo test -q -p flatshare-gateway --lib -- \
	  metrics::tests::the_checked_in_exposition_is_current metrics::tests::the_checked_in_node_exposition_is_current

gateway-fixtures: ## Write the gateway's fixtures that the engine's and the worker's tests read
	FLATSHARE_GATEWAY_WRITE_FIXTURES=1 cargo test -q -p flatshare-gateway --lib -- \
	  bounds::tests::the_reply_caps_fixture_is_current exchange::tests::the_errors_fixture_is_current

PROMTOOL ?= promtool
check-rules: ## Check the alert rules and run their tests (Prometheus 3.5's promtool)
	$(PROMTOOL) check rules ops/prometheus/rules.yml
	$(PROMTOOL) test rules ops/prometheus/rules.test.yml

# The records' own tables, computed again ------------------------------------------------------------------------------

E2_RESULTS := $(RESULTS)/2026-10-23-e2
E2_REPORT ?= build/reproduce-e2
E2_POINTS = $(wildcard $(E2_RESULTS)/*/*/run.json)
E2_REPORT_OF = cd python/flatshare_bench && uv run -q flatshare-bench e2 report $(abspath $(dir $(E2_POINTS))) --out $(abspath $(E2_REPORT))

.PHONY: reproduce-e2 reproduce-e2-w5 reproduce-e2-a100 reproduce-calibration
reproduce-e2: ## Every configuration an operator can deploy
	@$(E2_REPORT_OF)

reproduce-e2-w5: E2_RESULTS := $(RESULTS)/2026-10-24-e2-w5
reproduce-e2-w5: E2_REPORT := build/reproduce-e2-w5
reproduce-e2-w5: ## The main comparison
	@$(E2_REPORT_OF)

reproduce-e2-a100: E2_POINTS = $(wildcard $(foreach c,a100-r a100-tuned-r a100-prtuned-r,$(RESULTS)/2026-10-26-a100/e2/$(c)[0-9]/*/run.json))
reproduce-e2-a100: E2_REPORT := build/reproduce-e2-a100
reproduce-e2-a100: ## The A100
	@$(E2_REPORT_OF)

CALIBRATION_REPORT ?= build/reproduce-calibration
reproduce-calibration: ## The simulator against measured runs (EXPORTS=DIR CORPUS=DIR)
	@test -n "$(EXPORTS)" -a -n "$(CORPUS)" || { echo "EXPORTS=<the runs' exports> CORPUS=<the scaled traces>" >&2; exit 2; }
	cargo build --release --locked -p flatshare-sim
	uv run -q --no-project python crates/flatshare-sim/scripts/calibration.py report $(EXPORTS) $(CORPUS) \
	  target/release/flatshare-sim $(CALIBRATION_REPORT) >/dev/null
	@ls $(CALIBRATION_REPORT)/calibration.md
