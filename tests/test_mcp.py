# SPDX-License-Identifier: Apache-2.0
"""The MCP server's tools, called as the plain functions they are, and its registration.

The tools answer with JSON objects: ``status`` ``"ok"`` or ``"error"``, never an exception
for a circuit that is wrong. Every example circuit the guide shows must run.
"""

from __future__ import annotations

import asyncio

import pytest

import qhubsim
from qhubsim.mcp_server import (
    EXAMPLES,
    build_server,
    capabilities,
    check_circuit,
    explain_error,
    guide,
    simulate,
    write_circuit_prompt,
)

SHOTS = 500


def test_simulate_returns_counts_most_frequent_first() -> None:
    answer = simulate(EXAMPLES["bell"], shots=SHOTS, seed=7, device="cpu")
    assert answer["status"] == "ok"
    assert set(answer["counts"]) == {"00", "11"}
    assert sum(answer["counts"].values()) == SHOTS == answer["shots"]
    assert list(answer["counts"].values()) == sorted(answer["counts"].values(), reverse=True)
    assert (answer["distinct_outcomes"], answer["truncated"], answer["seed"]) == (2, False, 7)
    assert answer["metadata"]["dispatch_path"] == "stabilizer"


def test_simulate_is_reproducible_and_truncates() -> None:
    first = simulate(EXAMPLES["rotations"], shots=SHOTS, seed=3, device="cpu")
    again = simulate(EXAMPLES["rotations"], shots=SHOTS, seed=3, device="cpu")
    assert first["status"] == "ok" and first["counts"] == again["counts"]
    top = simulate(EXAMPLES["rotations"], shots=SHOTS, seed=3, device="cpu", max_outcomes=1)
    assert len(top["counts"]) == 1 and top["truncated"]
    assert top["distinct_outcomes"] == first["distinct_outcomes"] > 1
    assert next(iter(top["counts"].items())) == next(iter(first["counts"].items()))
    everything = simulate(EXAMPLES["rotations"], shots=SHOTS, seed=3, device="cpu",
                          max_outcomes=0)
    assert everything["counts"] == first["counts"] and not everything["truncated"]


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_every_example_checks_and_runs(name: str) -> None:
    plan = check_circuit(EXAMPLES[name])
    assert plan["status"] == "ok", plan
    answer = simulate(EXAMPLES[name], shots=SHOTS, seed=1, device="cpu")
    assert answer["status"] == "ok", answer
    assert sum(answer["counts"].values()) == SHOTS
    assert answer["metadata"]["dispatch_path"] == plan["dispatch_path"]
    assert all(len(key) == plan["num_clbits"] for key in answer["counts"])


def test_check_circuit_describes_without_running() -> None:
    bell = check_circuit(EXAMPLES["bell"])
    assert (bell["num_qubits"], bell["num_clbits"]) == (2, 2)
    assert not bell["has_noise"] and not bell["is_dynamic"]
    assert (bell["method"], bell["dispatch_path"]) == ("stabilizer", "stabilizer")
    assert "state_bytes" not in bell
    forced = check_circuit(EXAMPLES["bell"], method="statevector")
    assert forced["method"] == "statevector" and forced["state_bytes"] == 8 * 2 ** 2
    exact = check_circuit(EXAMPLES["noisy_bell"], method="density_matrix")
    assert exact["has_noise"] and exact["state_bytes"] == 8 * 4 ** 2
    teleport = check_circuit(EXAMPLES["teleport"])
    assert teleport["is_dynamic"] and (teleport["num_qubits"], teleport["num_clbits"]) == (3, 3)


def test_a_wrong_circuit_is_an_answer_with_a_location() -> None:
    text = "qubit[2] q;\nbit[2] c;\nfoo q[0];\nc = measure q;\n"
    for answer in (simulate(text, device="cpu"), check_circuit(text)):
        assert answer["status"] == "error"
        error = answer["error"]
        assert error["code"].startswith("E_CIRCUIT_") and error["family"] == "circuit"
        assert error["reason"]
        assert (error["location"]["file"], error["location"]["line"]) == ("<mcp>", 3)


def test_refusals_carry_their_codes() -> None:
    unmeasured = simulate("qubit[1] q;\nh q[0];\n", device="cpu")
    assert unmeasured["error"]["code"] == "E_CIRCUIT_EMPTY"
    dynamic_dm = check_circuit(EXAMPLES["teleport"], method="density_matrix")
    assert dynamic_dm["error"]["code"] == "E_ENGINE_FEATURE_UNSUPPORTED"
    assert simulate(EXAMPLES["bell"], shots=0, device="cpu")["status"] == "error"
    assert check_circuit(EXAMPLES["bell"], method="no such method")["status"] == "error"


def test_capabilities_lists_what_the_package_has() -> None:
    caps = capabilities()
    assert caps["version"] == qhubsim.__version__
    assert caps["backend"] in ("numpy", "cupy")
    assert caps["gates"]["h"] == {"params": [0, 0], "qubits": 1}
    assert caps["gates"]["cu"] == {"params": [3, 4], "qubits": 2}
    assert caps["gates"]["ccx"]["qubits"] == 3
    assert caps["noise_channels"]["depolarizing"] == ["probability", "bits"]
    assert len(caps["noise_channels"]) == 9
    assert {"statevector", "density_matrix", "stabilizer", "auto"} == set(caps["methods"])
    assert caps["examples"] == EXAMPLES


def test_explain_error_knows_every_code_form() -> None:
    for spelling in ("E_CIRCUIT_SYNTAX", "circuit_syntax", " Circuit_Syntax "):
        info = explain_error(spelling)
        assert (info["status"], info["code"], info["family"]) == (
            "ok", "E_CIRCUIT_SYNTAX", "circuit")
        assert info["exit_code"] == 7 and info["title"]
    unknown = explain_error("E_NO_SUCH_CODE")
    assert unknown["status"] == "error" and "E_CIRCUIT_SYNTAX" in unknown["known_codes"]


def test_guide_and_prompt_carry_the_examples() -> None:
    text = guide()
    for name, circuit in EXAMPLES.items():
        assert f"### {name}" in text and circuit in text
    prompt = write_circuit_prompt("a three-qubit GHZ state")
    assert "a three-qubit GHZ state" in prompt and text in prompt


def test_server_registers_the_tools_resource_and_prompt() -> None:
    server = build_server()
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    assert set(tools) == {"guide", "simulate", "check_circuit", "capabilities",
                          "explain_error"}
    assert "OpenQASM 3" in tools["simulate"].description
    assert [str(r.uri) for r in asyncio.run(server.list_resources())] == ["qhubsim://guide"]
    assert [p.name for p in asyncio.run(server.list_prompts())] == ["write_circuit"]
