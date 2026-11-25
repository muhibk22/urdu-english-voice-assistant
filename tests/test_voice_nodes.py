import asyncio
import unittest
from unittest.mock import patch

from livekit.agents import Agent
from livekit.agents.llm import ChatContext
from dl_voice_agent.config import Settings
from dl_voice_agent.voice import EducationAgent


class FakeEvents:
    def __init__(self):
        self.events = []
    def write(self, kind, **kwargs):
        self.events.append(kind)


class VoiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_current_evidence_replaces_old_context_and_no_business_tools(self):
        captured = []
        async def fake_default(agent, context, tools, settings):
            captured.append((context, tools))
            yield "A reply"
        events = FakeEvents()
        agent = EducationAgent(None, Settings(rag=False), events)
        context = ChatContext()
        context.add_message(role="system", content="OLD EVIDENCE MUST NOT LEAK")
        context.add_message(role="user", content="New question")
        with patch.object(Agent.default, "llm_node", new=fake_default):
            replies = [reply async for reply in agent.llm_node(context, ["old-business-tool"], {})]
        self.assertEqual(replies, ["A reply"])
        self.assertEqual(captured[0][1], [])
        contents = " ".join(m.text_content or "" for m in captured[0][0].items)
        self.assertNotIn("OLD EVIDENCE", contents)
        self.assertIn("New question", contents)

    async def test_split_citations_and_urls_are_removed_before_tts(self):
        seen = []
        async def fake_default(agent, text, settings):
            async for piece in text:
                seen.append(piece)
            yield "fake-frame"
        async def chunks():
            for piece in ("A reply [man-", "cs-english] at https://", "example.edu/info"):
                yield piece
        agent = EducationAgent(None, Settings(rag=False), FakeEvents())
        with patch.object(Agent.default, "tts_node", new=fake_default):
            frames = [frame async for frame in agent.tts_node(chunks(), {})]
        self.assertEqual(frames, ["fake-frame"])
        self.assertNotIn("man-cs", "".join(seen))
        self.assertNotIn("https", "".join(seen))

    async def test_cancelled_generation_is_not_swallowed(self):
        async def fake_default(agent, context, tools, settings):
            yield "first"
            await asyncio.sleep(60)
            yield "stale"
        events = FakeEvents()
        agent = EducationAgent(None, Settings(rag=False), events)
        context = ChatContext()
        context.add_message(role="user", content="Question")
        with patch.object(Agent.default, "llm_node", new=fake_default):
            stream = agent.llm_node(context, [], {})
            self.assertEqual(await anext(stream), "first")
            pending = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending
        self.assertIn("generation_cancelled", events.events)


if __name__ == "__main__":
    unittest.main()
