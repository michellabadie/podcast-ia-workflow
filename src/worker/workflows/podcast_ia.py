"""Podcast IA: turn a news digest into a ready-to-listen MP3 podcast.

The workflow takes raw news notes (or a ready-made script), formats them as a
natural French podcast script, synthesizes the audio with Voxtral TTS, and
publishes the MP3 to the Mistral Files API, returning a signed URL.

All network and SDK I/O lives in activities; the workflow only orchestrates.
"""

from datetime import timedelta

import mistralai.workflows as workflows
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    UserMessage,
    mistralai_chat_complete,
)
from pydantic import BaseModel, Field

TTS_MODEL = "voxtral-mini-tts-3-0"
SCRIPT_MODEL = "mistral-large-latest"
DEFAULT_VOICE = "voice_592"  # Marie, French, Voxtral 3 preset


class PodcastInput(BaseModel):
    """Input of the podcast workflow.

    Provide ``script`` to skip the writing step, or ``digest`` with raw news
    notes that the model turns into a spoken-style script.
    """

    title: str = Field(default="Le Flash IA", description="Podcast title, spoken in the intro.")
    digest: str = Field(default="", description="Raw news notes to format into a script.")
    script: str = Field(default="", description="Ready-made script; skips the writing step.")
    voice_id: str = Field(default=DEFAULT_VOICE, description="Voxtral voice ID.")
    dry_run: bool = Field(default=False, description="Return the script without generating audio.")
    include_audio_b64: bool = Field(
        default=False,
        description="Also return the MP3 as a base64 string in 'audio_base64' so it can be attached to an email.",
    )


class PodcastOutput(BaseModel):
    """Result of the podcast workflow."""

    title: str
    script: str
    audio_url: str = ""
    audio_file_id: str = ""
    audio_size_bytes: int = 0
    audio_base64: str = ""


class _ScriptActivityInput(BaseModel):
    title: str
    digest: str


class _AudioActivityInput(BaseModel):
    script: str
    voice_id: str
    include_audio_b64: bool = False


class _PublishedAudio(BaseModel):
    url: str
    file_id: str
    size_bytes: int
    audio_base64: str = ""


@workflows.activity(
    name="podcast_ia.write_script",
    start_to_close_timeout=timedelta(minutes=5),
)
async def write_script(data: _ScriptActivityInput) -> str:
    """Turn raw news notes into a natural, spoken-style French podcast script."""
    request = ChatCompletionRequest(
        model=SCRIPT_MODEL,
        messages=[
            UserMessage(
                content=(
                    "Tu es un rédacteur de podcasts. Transforme les notes d'actualité "
                    "ci-dessous en script de podcast en français, à lire à voix haute. "
                    "Contraintes : un ton naturel et dynamique, des phrases courtes, "
                    "pas d'en-têtes ni de listes à puces, pas de sigles non développés, "
                    "pas de markdown, pas d'émojis, une intro qui salue l'auditeur et "
                    "annonce le sujet, une conclusion qui invite à la prochaine écoute, "
                    "et une durée cible de 3 à 4 minutes à l'oral. Reponds uniquement "
                    "avec le script.

"
                    f"Titre du podcast : {data.title}

"
                    f"Notes d'actualité :
{data.digest}"
                )
            )
        ],
    )
    result = await mistralai_chat_complete(request)
    content = result.choices[0].message.content
    if isinstance(content, list):
        # Content-block answers (e.g. reasoning models): join the text parts.
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif hasattr(block, "text") and isinstance(getattr(block, "text"), str):
                parts.append(block.text)
        content = "".join(parts)
    return content if isinstance(content, str) else ""


@workflows.activity(
    name="podcast_ia.generate_and_publish",
    start_to_close_timeout=timedelta(minutes=10),
)
async def generate_and_publish(data: _AudioActivityInput, title: str) -> _PublishedAudio:
    """Synthesize the script to MP3 and publish it, returning only JSON-safe metadata.

    Raw MP3 bytes cannot cross the workflow boundary, but a base64 string is
    JSON-safe: when 'include_audio_b64' is set, the caller receives the audio
    inline (a few MB of base64) in addition to the signed URL.
    """
    import base64
    import io
    import os

    from mistralai.workflows.plugins.mistralai import get_mistral_client

    # The deployment's service account cannot write to the Files API, so use the
    # workspace key when it is bound (secret "MISTRAL_API_KEY" -> PODCAST_API_KEY).
    api_key = os.environ.get("PODCAST_API_KEY")
    if api_key:
        from mistralai.client import Mistral

        client = Mistral(api_key=api_key)
    else:
        client = get_mistral_client()
    response = await client.audio.speech.complete_async(
        model=TTS_MODEL,
        input=data.script,
        voice_id=data.voice_id,
        response_format="mp3",
    )
    audio = base64.b64decode(response.audio_data)
    audio_b64 = base64.b64encode(audio).decode("ascii") if data.include_audio_b64 else ""
    buffer = io.BytesIO(audio)
    buffer.name = f"{title}.mp3"
    uploaded = await client.files.upload_async(
        file={"content": buffer, "file_name": buffer.name},
        purpose="audio",
    )
    signed = await client.files.get_signed_url_async(file_id=uploaded.id)
    url = getattr(signed, "url", None) or getattr(signed, "signed_url", "") or str(signed)
    return _PublishedAudio(
        url=url,
        file_id=uploaded.id,
        size_bytes=len(audio),
        audio_base64=audio_b64,
    )


@workflows.workflow.define(name="podcast_ia")
class PodcastIaWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, data: PodcastInput) -> PodcastOutput:
        if data.script:
            script = data.script
        elif data.digest:
            script = await write_script(_ScriptActivityInput(title=data.title, digest=data.digest))
        else:
            raise ValueError("Provide either 'digest' (raw news notes) or 'script'.")

        if data.dry_run:
            return PodcastOutput(title=data.title, script=script)

        published = await generate_and_publish(
            _AudioActivityInput(
                script=script,
                voice_id=data.voice_id,
                include_audio_b64=data.include_audio_b64,
            ),
            data.title,
        )
        return PodcastOutput(
            title=data.title,
            script=script,
            audio_url=published.url,
            audio_file_id=published.file_id,
            audio_size_bytes=published.size_bytes,
            audio_base64=published.audio_base64,
        )
