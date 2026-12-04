"""Podcast IA workflow: orchestration tests against the in-memory test server.

Both tests exercise paths that never call the plugin activities, so no network
mocking is needed: an explicit script with ``dry_run`` short-circuits before any
Mistral call, and missing input raises before any activity runs.
"""

import asyncio
from datetime import timedelta

import worker.workflows.podcast_ia as podcast_ia
from worker.workflows.podcast_ia import PodcastIaWorkflow

ACTIVITIES = [podcast_ia.write_script, podcast_ia.generate_audio, podcast_ia.publish_audio]


async def test_dry_run_returns_script_without_audio(temporal_env) -> None:
    from mistralai.workflows.testing import create_test_worker

    async with create_test_worker(temporal_env, workflows=[PodcastIaWorkflow], activities=ACTIVITIES):
        handle = await temporal_env.client.start_workflow(
            "podcast_ia",
            {"script": "Bonjour, voici le flash IA.", "dry_run": True},
            id="test-podcast-dry-run",
            task_queue="test-task-queue",
            execution_timeout=timedelta(seconds=10),
        )
        result = await asyncio.wait_for(handle.result(), timeout=15)

    assert result["script"] == "Bonjour, voici le flash IA."
    assert result["audio_url"] == ""
    assert result["audio_size_bytes"] == 0


async def test_missing_input_raises(temporal_env) -> None:
    from mistralai.workflows.testing import create_test_worker

    async with create_test_worker(temporal_env, workflows=[PodcastIaWorkflow], activities=ACTIVITIES):
        handle = await temporal_env.client.start_workflow(
            "podcast_ia",
            {},
            id="test-podcast-missing-input",
            task_queue="test-task-queue",
            execution_timeout=timedelta(seconds=10),
        )
        try:
            await asyncio.wait_for(handle.result(), timeout=15)
        except Exception:  # noqa: BLE001 — the engine wraps the workflow's ValueError
            return
    raise AssertionError("empty input should have failed the execution")
