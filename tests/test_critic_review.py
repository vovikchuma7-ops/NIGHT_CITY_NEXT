import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from jarvis.agents.critic import CriticAgent
from jarvis.core.brain import BrainReply, _http_failure
from jarvis.core.events import Event, EventKind
from jarvis.core.orchestrator import Orchestrator, _tool_evidence
from jarvis.core.review_checks import citation_evidence, remove_duplicate_review, reviewed_answer, source_digest, stdout_only


class FakeBrain:
    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error
        self.last_messages = None
        self.last_schemas = None

    async def chat(self, messages, tool_schemas=None):
        self.last_messages = messages
        self.last_schemas = tool_schemas
        if self.error:
            raise self.error
        return self.reply


class CriticReviewTests(unittest.IsolatedAsyncioTestCase):
    def test_only_exact_repeated_review_list_is_removed(self):
        facts = "1. First [source](https://example.org)\n2. Second [source](https://example.org)"
        original = "### RESEARCH\n" + facts + "\n\n### CODE\n17"
        repeated = original + "\n\n### CRITIC\n" + facts
        self.assertEqual(remove_duplicate_review(repeated), original)
        with_verdict = original + "\n\n### CRITIC\nVERDICT: PASS\n" + facts
        self.assertEqual(reviewed_answer(with_verdict, "needs_work"), "VERDICT: NEEDS_WORK\n\n" + original)
        for text in (original, repeated + " — unsupported", "~~~\n" + repeated, repeated + "\n3. Third"):
            self.assertEqual(remove_duplicate_review(text), text)

    def test_composer_uses_page_and_separate_numeric_evidence_by_task(self):
        record = dict(index=0, status="COMPLETED", agent="research", result="unverified summary")
        results = [
            dict(task_index=0, tool="web_fetch", ok=True, result="EXTRACTED_TEXT_BEGIN\noriginal text"),
            dict(task_index=1, tool="run_python", ok=True, result="$ path\nreturncode: 0\n--- stdout ---\n38\n"),
            dict(task_index=2, tool="web_fetch", ok=True, result="EXTRACTED_TEXT_BEGIN\nunrelated"),
        ]
        facts = citation_evidence(record, results)
        self.assertIn("original text", facts)
        self.assertNotIn("summary", facts)
        self.assertNotIn("unrelated", facts)
        numeric = citation_evidence(dict(record, index=1, agent="code"), results)
        self.assertIn("38", numeric)
        self.assertNotIn("path", numeric)
        self.assertEqual(citation_evidence(dict(record, status="FAILED"), results), record["result"])

    async def test_example_variable_is_not_evidence_of_a_mandatory_setting(self):
        orch = self.make_orchestrator(FakeBrain(BrainReply(text="VERDICT: PASS")))
        raw = ("WEB_FETCH_EVIDENCE\nHTTP_STATUS: 200\nFINAL_URL: https://example.org/key\n"
               "EXTRACTED_TEXT_BEGIN\nCloud access needs a key.\nAPI example\nSet SAMPLE_KEY for curl.")
        query = "Give clickable citations"
        for claim, verdict in (
            ("Cloud requests require SAMPLE_KEY.", "needs_work"),
            ("Доступ требует переменной SAMPLE_KEY.", "needs_work"),
            ("Cloud requests require a key. The example sets SAMPLE_KEY.", "pass"),
            ("Cloud requests require a key.", "pass"),
        ):
            ev = await orch._emit_critic_review(query, claim + " [source](https://example.org/key)",
                {"tool_results": [{"tool": "web_fetch", "ok": True, "result": raw}]})
            self.assertEqual(ev.payload["status"], verdict)

    async def test_no_streamed_guess_if_new_snippet_was_not_run(self):
        async def stream(messages, *, tool_schemas, on_delta):
            self.assertEqual([m["role"] for m in messages], ["system", "user"])
            on_delta("25")
            return BrainReply("25")

        brain = FakeBrain(BrainReply("VERDICT: PASS"))
        brain.chat_stream = stream
        orch = self.make_orchestrator(brain)
        orch._history = [{"role": "assistant", "content": "Previous request was denied."}]
        orch.agents = orch._active_agent = None
        orch.cfg = SimpleNamespace(model=SimpleNamespace(model="qwen3.5:4b", native_tool_calls=True))
        orch.memory = Mock()
        orch._auto_remember = AsyncMock()
        orch._maybe_compact_history = AsyncMock(return_value=False)
        orch._maybe_plan = AsyncMock(return_value="")
        orch._recall_for = AsyncMock(return_value=[])
        orch._system_prompt = lambda: "System"
        orch._tool_schemas = lambda: [{"name": "run_python"}]
        request = "Вызови run_python. Только точный вывод.\n\x60\x60\x60python\nprint(30)\n\x60\x60\x60"
        with patch("jarvis.core.orchestrator.core_reply", return_value=None):
            events = [e async for e in orch.handle_user_message(request)]
        self.assertFalse(any(e.kind is EventKind.STREAM_DELTA for e in events))
        self.assertEqual(events[-3].payload["status"], "unclear")
        self.assertIn("не состоялся", events[-2].text)
        self.assertNotIn("25", events[-2].text)
        self.assertEqual(orch._history[0]["content"], "Previous request was denied.")

    async def test_incomplete_reflection_cannot_trigger_a_second_action(self):
        orch = self.make_orchestrator(FakeBrain())
        orch._current_plan = "1. Fetch the requested source."
        for reply in (BrainReply("Use web_fetch", finish_reason="length"),
                      BrainReply("x" * 301), BrainReply("Use web_fetch\nThen continue"), BrainReply("DONE")):
            orch.brain.reply = reply
            self.assertIsNone(await orch._reflect("Find a source", "Here", []))
        orch.brain.reply = BrainReply("Use web_fetch to read the source.")
        self.assertEqual(await orch._reflect("Find a source", "Here", []), orch.brain.reply.text)

    async def test_planner_does_not_inject_an_unfinished_or_oversized_draft(self):
        orch = self.make_orchestrator(FakeBrain())
        orch.cfg = SimpleNamespace(ultimate=SimpleNamespace(
            enabled=True, autonomous_planning=True, plan_min_chars=20))
        valid = "1. Find the document\n2. Verify the cited page"
        for reply in (
            BrainReply("Thinking process:\n" + valid), BrainReply("1. " + "x" * 2000),
            BrainReply(valid, finish_reason="length"), BrainReply("1. <think>unfinished"),
            BrainReply("\n".join(f"{n}. Step" for n in range(1, 8))),
        ):
            orch._chat_for = AsyncMock(return_value=reply)
            self.assertEqual(await orch._maybe_plan("Find and verify the documentation"), "")
        orch._chat_for = AsyncMock(return_value=BrainReply(valid))
        self.assertEqual(await orch._maybe_plan("Find and verify the documentation"), valid)

    async def test_prior_stdout_is_scoped_to_live_history_and_cannot_prove_a_new_run(self):
        brain = FakeBrain(BrainReply(text="VERDICT: PASS"))
        orch = self.make_orchestrator(brain)
        orch.memory = Mock()
        orch._auto_remember = AsyncMock()
        orch._active_agent = None
        orch.cfg = SimpleNamespace(model=SimpleNamespace(model="qwen3:4b"))
        request = "Не вызывай инструменты. Какое число вывел последний успешно выполненный код Python в этом диалоге? Ответь только целым числом."
        record = {"tool": "run_python", "ok": True, "result": "returncode: 0\n--- stdout ---\n42\r\n"}
        message = {"role": "tool", "name": "run_python", "content": record["result"]}
        orch._history = [message]
        orch._previous_python = (message, record)
        events = [e async for e in orch.handle_user_message(request)]
        self.assertEqual(events[-2].text, "42")
        self.assertEqual(events[-3].payload["status"], "pass")
        self.assertIn("PRIOR TOOL RECORD", brain.last_messages[-1]["content"])
        audit = {"previous_python": record}
        ev = await orch._emit_critic_review(request, "25", audit)
        self.assertEqual(ev.payload["status"], "needs_work")
        ev = await orch._emit_critic_review("Python: точный вывод print(42)", "42", audit)
        self.assertEqual(ev.payload["status"], "unclear")
        orch.reset()
        events = [e async for e in orch.handle_user_message(request)]
        self.assertNotIn("42", events[-2].text)
        self.assertEqual(events[-3].payload["status"], "unclear")

    async def test_exact_output_requires_last_complete_matching_execution(self):
        orch = self.make_orchestrator(FakeBrain(BrainReply(text="VERDICT: PASS")))
        request = "Вызови run_python. Только точный вывод.\n\x60\x60\x60python\nprint(17)\n\x60\x60\x60"
        self.assertTrue(stdout_only(request))
        self.assertFalse(stdout_only(request + "\nЗатем объясни алгоритм."))
        payload = {"tool": "run_python", "ok": True, "code_sha256": source_digest("print(17)\r\n")}
        raw = "returncode: 0\n--- stdout ---\n17\n"
        def evidence(body):
            return _tool_evidence(Event(EventKind.TOOL_RESULT, text=body, payload=payload))

        good = evidence(raw)
        for last, expected in (
            (good, "pass"), (dict(good, ok=False, denied=True), "unclear"),
            (dict(good, code_sha256=source_digest("print(99)")), "unclear"),
            (evidence(raw.replace("code: 0", "code: 1")), "unclear"),
            (evidence(raw.replace("--- stdout", "TIMED OUT\n--- stdout")), "unclear"),
            (evidence(raw + "[clipped]"), "unclear"),
            (evidence(raw + "--- stderr ---\nother"), "unclear"),
            (evidence(" " * (2500 - len(raw)) + raw + "18"), "unclear"),
        ):
            ev = await orch._emit_critic_review(request, "17", {"tool_results": [good, last]})
            self.assertEqual(ev.payload["status"], expected)
        for wrong in ("-17", "0.17", "17,5", "17.1", "117"):
            ev = await orch._emit_critic_review("run_python stdout", wrong, {"tool_results": [good]})
            self.assertEqual(ev.payload["status"], "needs_work")

    async def test_plan_joins_and_cycle_even_with_affirmative_reviewer(self):
        orch = self.make_orchestrator(FakeBrain(BrainReply(text="VERDICT: PASS")))
        task = ("Укажи порядок. A — ввод, B — сборка, C — тест, D — выпуск. "
                "B и C после A. D после B и C. Только буквы через пробел.")
        for answer in ("A B D C", "A C D B", "C A B D", "A,B,C,D", "A B X D"):
            ev = await orch._emit_critic_review(task, answer)
            self.assertEqual(ev.payload["status"], "needs_work")
            self.assertNotIn("ordered_steps", ev.payload)
        for answer in ("A B C D", "A C B D"):
            ev = await orch._emit_critic_review(task, answer)
            self.assertEqual(ev.payload["status"], "pass")
        cycle = task + " B после D. При цикле ответь только ЦИКЛ."
        ev = await orch._emit_critic_review(cycle, "A C B D")
        self.assertEqual(ev.payload["ordered_steps"], "ЦИКЛ")
        self.assertEqual((await orch._emit_critic_review(cycle, "ЦИКЛ")).payload["status"], "pass")
        unique = task.replace("через пробел", "через запятую без пробелов") + " C после B."
        ev = await orch._emit_critic_review(unique, "A C B D")
        self.assertEqual(ev.payload["ordered_steps"], "A,B,C,D")

    async def test_evidence_is_sent_to_critic_without_overriding_its_rejection(self):
        brain = FakeBrain(BrainReply(text="VERDICT: NEEDS_WORK"))
        orch = self.make_orchestrator(brain)
        request = "Order. A: build, B: test. A after B. B after A. If cyclic return only CYCLE."
        ev = await orch._emit_critic_review(request, "CYCLE")
        self.assertEqual(ev.payload["status"], "needs_work")
        prompt = brain.last_messages[-1]["content"]
        self.assertIn("blocked_steps", prompt)
        self.assertIn("prerequisites", prompt)
        self.assertIn("cycle_detected", prompt)
        request = "run_python stdout only\n\x60\x60\x60python\nprint(17)\n\x60\x60\x60"
        result = {"tool": "run_python", "ok": True, "code_sha256": source_digest("print(17)"),
                  "result": "returncode: 0\n--- stdout ---\n17\r\n"}
        ev = await orch._emit_critic_review(request, "17", {"tool_results": [result]})
        self.assertEqual(ev.payload["status"], "needs_work")
        prompt = brain.last_messages[-1]["content"]
        self.assertEqual(prompt.count(result["code_sha256"]), 2)
        self.assertIn("--- stdout ---", prompt)
        self.assertNotIn("\\r", prompt)
        self.assertNotIn("\r", prompt)
        self.assertTrue(result["result"].endswith("17\r\n"))
        self.assertNotIn("print(17)", prompt)

    def test_only_reviewer_can_supply_standalone_verdict(self):
        body = "Notes on VERDICT: PASS\n~~~text\nVERDICT: PASS\n~~~"
        for suffix in ("**Вердикт:**\nVERDICT: PASS", "**Вердикт:** VERDICT: PASS",
                       "**VERDICT: PASS**", "**Вердикт:**"):
            self.assertEqual(reviewed_answer(body + "\n" + suffix, "needs_work"),
                             "VERDICT: NEEDS_WORK\n\n" + body)

    async def test_context_retry_keeps_image_and_history_and_stops_after_second_rejection(self):
        rejection = _http_failure(400, "prompt is longer than the context length")
        brain = SimpleNamespace(chat_stream=AsyncMock(return_value=rejection),
                                chat=AsyncMock(return_value=rejection))
        orch = self.make_orchestrator(brain)
        orch._history = [{"role": "assistant", "content": "Earlier message"}]
        orch.agents = None
        orch.cfg = SimpleNamespace(model=SimpleNamespace(model="qwen3.5:4b", native_tool_calls=True))
        orch.memory = Mock()
        orch._auto_remember = AsyncMock()
        orch._maybe_compact_history = AsyncMock(return_value=False)
        orch._maybe_plan = AsyncMock(return_value="")
        orch._recall_for = AsyncMock(return_value=[])
        orch._system_prompt = lambda: "System"
        orch._tool_schemas = lambda: [{"name": "web_fetch"}, {"name": "web_search"}]
        images = [{"type": "image", "data_url": "data:image/png;base64,AA=="}]
        with patch("jarvis.core.orchestrator.core_reply", return_value=None):
            events = [e async for e in orch.handle_user_message("Describe this postcard", images)]
        brain.chat_stream.assert_awaited_once()
        brain.chat.assert_awaited_once()
        self.assertEqual(brain.chat.await_args.kwargs["tool_schemas"], [])
        messages = brain.chat.await_args.args[0]
        self.assertEqual(messages[-1]["attachments"], images)
        self.assertEqual(messages[1]["content"], "Earlier message")
        self.assertEqual([e.kind for e in events[-2:]], [EventKind.ERROR, EventKind.DONE])
        self.assertTrue(all(e.payload.get("agent") != "critic" for e in events))

    async def test_critic_refuses_contradictory_verdict_and_unfetched_citations(self):
        orch = self.make_orchestrator(FakeBrain(BrainReply(text="VERDICT: PASS")))
        audit = {"tasks": [{"status": "COMPLETED"}], "tool_results": [
            {"tool": "web_fetch", "ok": True, "result": "WEB_FETCH_EVIDENCE\nHTTP_STATUS: 200\n"
             "FINAL_URL: https://example.org/a\nCONTENT_CHARS: 4\nEXTRACTED_TEXT_BEGIN\nText\nEXTRACTED_TEXT_END"}]}
        for text, status in (
            ("**VERDICT: NEEDS_WORK**\n[Source](https://example.org/a)", "needs_work"),
            ("[Source](https://example.org/b)", "needs_work"),
            ("[A](https://example.org/a) [B](https://example.org/b)", "needs_work"),
            ("[A](https://example.org/a) [stdout](file:///C:/python.exe)", "needs_work"),
            ("[A](https://example.org/a) [stdout](<file:///C:/python.exe>)", "needs_work"),
            ("[Source](https://example.org/a#start)", "pass"),
        ):
            ev = await orch._emit_critic_review("Give clickable citations", text, audit)
            self.assertEqual(ev.payload["status"], status)
        self.assertIn("FINAL_URL", orch.brain.last_messages[-1]["content"])
        for bad in ("", "FINAL_URL: https://example.org/a\n", audit["tool_results"][0]["result"].replace("200", "404")):
            ev = await orch._emit_critic_review("Give clickable citations", "[A](https://example.org/a)",
                {"tool_results": [{"tool": "web_fetch", "ok": True, "result": bad}]})
            self.assertEqual(ev.payload["status"], "needs_work")
        ev = await orch._emit_critic_review("Exactly three facts with clickable citations",
                                           "[A](https://example.org/a)", audit)
        self.assertEqual(ev.payload["status"], "needs_work")
        for claims, expected in ((["Text"] * 3, "needs_work"), (["A", "B", "C"], "pass")):
            text = "\n".join(f"{n}. {claim} [source](https://example.org/a)"
                             for n, claim in enumerate(claims, 1))
            ev = await orch._emit_critic_review("Exactly three facts with clickable citations", text, audit)
            self.assertEqual(ev.payload["status"], expected)

    async def test_one_refuted_omission_cannot_clear_another_finding(self):
        brain = FakeBrain(BrainReply(text="VERDICT: NEEDS_WORK\nThe assistant missed listing "
                                         "vision_tools_optional. The calculation is incorrect."))
        orch = self.make_orchestrator(brain)
        event = await orch._emit_critic_review("List and count", "vision_tools_optional. Total 7.")
        self.assertEqual(event.payload["status"], "needs_work")

    async def test_prediction_requires_actual_python_stdout(self):
        orch = self.make_orchestrator(FakeBrain(BrainReply(text="VERDICT: PASS")))
        request = "Python: точный вывод print(17)"
        result = {"tool": "run_python", "ok": True, "result": "returncode: 0\n--- stdout ---\n17\n"}
        for evidence, answer, status in (
            ([], "17", "unclear"), ([dict(result, ok=False)], "17", "unclear"),
            ([result], "117", "needs_work"), ([result], "17", "pass"),
        ):
            ev = await orch._emit_critic_review(request, answer, {"tool_results": evidence})
            self.assertEqual(ev.payload["status"], status)
        ev = await orch._emit_critic_review("Explain stdout", "A stream.")
        self.assertEqual(ev.payload["status"], "pass")

    async def test_labelled_plan_dependencies(self):
        orch = self.make_orchestrator(FakeBrain(BrainReply(text="VERDICT: PASS")))
        task = ("Укажи шаги в порядке выполнения. T — тест, S — сборка, D — доставка. "
                "Тест после сборки, доставка после теста.")
        for answer, status in (("T S D", "needs_work"), ("S D T", "needs_work"),
                               ("S S D", "needs_work"), ("S T D", "pass")):
            ev = await orch._emit_critic_review(task, answer)
            self.assertEqual(ev.payload["status"], status)
        ev = await orch._emit_critic_review(task + " Буквы через пробел.", "T S D")
        self.assertEqual(ev.payload["ordered_steps"], "S T D")
        for constraints in ("S before D", "S before D, D before S"):
            ev = await orch._emit_critic_review(
                f"Order space-separated labels. S: start, D: delivery, T: test. {constraints}.",
                "D S T",
            )
            self.assertNotIn("ordered_steps", ev.payload)

    async def test_vision_review_checks_actual_image_instead_of_tool_catalog(self):
        brain = FakeBrain(BrainReply(text="VERDICT: PASS"))
        orch = self.make_orchestrator(brain)
        images = [{"type": "image", "data_url": "data:image/png;base64,AA=="}]
        await orch._critic_review("read this", "text", {"image_attachments_data": images})
        user = brain.last_messages[-1]
        self.assertEqual(user["attachments"], images)
        self.assertNotIn("runtime_configuration", user["content"])
        self.assertNotIn("base64", user["content"])

    async def test_truncated_review_cannot_pass(self):
        orch = self.make_orchestrator(FakeBrain(BrainReply(text="VERDICT: PASS", finish_reason="length")))
        ev = await orch._emit_critic_review("test", "answer")
        self.assertEqual(ev.payload["status"], "unavailable")

    async def test_revision_preserves_images_and_does_not_replace_answer_with_error(self):
        brain = FakeBrain(_http_failure(400, "the prompt is longer than the context length"))
        self.assertEqual(brain.reply.error, "context")
        self.assertEqual(_http_failure(400, "invalid model").error, "http")
        orch = self.make_orchestrator(brain)
        images = [{"type": "image", "data_url": "data:image/png;base64,AA=="}]
        answer = await orch._revise_after_critic("read this", "first", "check", images=images)
        self.assertEqual(answer, "first")
        self.assertEqual(brain.last_messages[-1]["attachments"], images)

    async def test_wan_clip_length_is_not_generation_time(self):
        orch = self.make_orchestrator(FakeBrain(BrainReply(text="VERDICT: PASS")))
        audit = {"tool_results": [{"tool": "generate_wan_video", "ok": True,
                                  "duration_s": 380.94, "result": '{"seconds": 1.0625}'}]}
        event = await orch._emit_critic_review("Создай видео", "Видео сгенерировано за 1,0625 секунды.", audit)
        self.assertEqual(event.payload["status"], "needs_work")
        event = await orch._emit_critic_review("Создай видео", "Длительность ролика — 1,0625 секунды.", audit)
        self.assertEqual(event.payload["status"], "pass")

    def make_orchestrator(self, brain):
        orch = Orchestrator.__new__(Orchestrator)
        orch.brain = brain
        orch._critic_agent = CriticAgent()
        return orch

    async def test_critic_runs_without_tools_and_returns_review(self):
        brain = FakeBrain(BrainReply(text="VERDICT: PASS\nNo unsupported claims."))
        orch = self.make_orchestrator(brain)

        review = await orch._critic_review("Проверь ответ", "Готово")

        self.assertIn("VERDICT: PASS", review)
        self.assertEqual(brain.last_schemas, [])
        self.assertIn("USER REQUEST", brain.last_messages[-1]["content"])
        self.assertIn("COMPLETED ANSWER", brain.last_messages[-1]["content"])

    async def test_critic_receives_the_streaming_turns_recorded_tool_result(self):
        brain = FakeBrain(BrainReply(text="VERDICT: PASS"))
        orch = self.make_orchestrator(brain)

        await orch._critic_review("Render one clip.", "Saved output.mp4.", {
            "response_source": "live LLM inference",
            "tool_results": [{"tool": "render_video", "ok": True, "result": "output.mp4"}],
        })

        evidence = brain.last_messages[-1]["content"].split("TOOL EVIDENCE:", 1)[1]
        self.assertIn("render_video", evidence)
        self.assertIn("output.mp4", evidence)
        self.assertNotIn("runtime_configuration", evidence)

    async def test_critic_failure_is_reported_without_losing_original_answer(self):
        brain = FakeBrain(error=RuntimeError("offline"))
        orch = self.make_orchestrator(brain)

        review = await orch._critic_review("request", "original answer")

        self.assertTrue(review.startswith("unavailable:"))

    async def test_empty_answer_does_not_call_model(self):
        brain = FakeBrain()
        orch = self.make_orchestrator(brain)

        review = await orch._critic_review("request", "  ")

        self.assertTrue(review.startswith("unavailable:"))
        self.assertIsNone(brain.last_messages)

    async def test_critic_revision_is_tool_free_and_uses_review_findings(self):
        brain = FakeBrain(BrainReply(text="Я отвечаю как qwen3:4b. Тест основного чата пройден."))
        orch = self.make_orchestrator(brain)

        revised = await orch._revise_after_critic(
            "Назови модель и подтверди прохождение теста.",
            "В конфигурации указана openai_compatible.",
            "VERDICT: NEEDS_WORK\nНе названо имя модели и нет прямого ответа.",
        )

        self.assertIn("qwen3:4b", revised)
        self.assertIn("Тест основного чата пройден", revised)
        self.assertEqual(brain.last_schemas, [])
        self.assertIn("QUALITY REVIEW", brain.last_messages[-1]["content"])

    async def test_critic_verdict_is_parsed_after_model_preamble(self):
        brain = FakeBrain(BrainReply(text=(
            "### Expert Review\nOverall assessment\nVERDICT: PASS\nNo issues."
        )))
        orch = self.make_orchestrator(brain)

        event = await orch._emit_critic_review("request", "answer")

        self.assertEqual(event.payload["status"], "pass")
        self.assertTrue(event.payload["suppress_chat"])

    async def test_affirmative_prose_review_is_classified_as_pass(self):
        brain = FakeBrain(BrainReply(text=(
            "After review, the assistant's answer is correct and consistent "
            "with the evidence. Verdict: Correct. No issues found."
        )))
        orch = self.make_orchestrator(brain)

        event = await orch._emit_critic_review("request", "answer")

        self.assertEqual(event.payload["status"], "pass")
        self.assertTrue(event.payload["suppress_chat"])

    async def test_correct_runtime_disclaimer_does_not_turn_positive_review_into_needs_work(self):
        brain = FakeBrain(BrainReply(text=(
            "I can confirm the assistant's answer is correct and consistent with the evidence. "
            "The model and registered tools match the runtime configuration. "
            "The disclaimer that configuration does not by itself prove external endpoint "
            "reachability is also correct. Verdict: Correct. No issues found."
        )))
        orch = self.make_orchestrator(brain)

        event = await orch._emit_critic_review("request", "answer")

        self.assertEqual(event.payload["status"], "pass")

    async def test_prose_review_with_actionable_defect_is_needs_work(self):
        brain = FakeBrain(BrainReply(text=(
            "The answer is mostly correct. However, the model name is missing "
            "and the answer does not identify the provider."
        )))
        orch = self.make_orchestrator(brain)

        event = await orch._emit_critic_review("request", "answer")

        self.assertEqual(event.payload["status"], "needs_work")

    async def test_critic_cannot_flag_plugin_as_omitted_when_answer_lists_it(self):
        brain = FakeBrain(BrainReply(text=(
            "### Expert Review\nVERDICT: NEEDS_WORK\n"
            "The assistant missed listing vision_tools_optional."
        )))
        orch = self.make_orchestrator(brain)

        event = await orch._emit_critic_review(
            "List plugin statuses",
            "Enabled but without tools: vision_tools_optional and voice_tools_optional.",
        )

        self.assertEqual(event.payload["status"], "pass")
        self.assertIn("contradicted by the completed answer", event.payload["review"])
        self.assertTrue(event.payload["suppress_chat"])

    async def test_critic_receives_effective_per_agent_tool_access(self):
        brain = FakeBrain(BrainReply(text="VERDICT: PASS\nAccess policy matches the registry."))
        orch = self.make_orchestrator(brain)
        orch.cfg = SimpleNamespace(
            model=SimpleNamespace(provider="local", model="test-model", endpoint="local"),
            plugins={},
        )
        orch.registry = SimpleNamespace(all_tools=lambda: [
            SimpleNamespace(name="web_search", plugin="web_tools"),
            SimpleNamespace(name="read_file", plugin="file_tools"),
            SimpleNamespace(name="run_python", plugin="code_tools"),
        ])
        orch.agents = SimpleNamespace(
            names=lambda: ["executor", "research", "planner"],
            list=lambda: [
                SimpleNamespace(name="executor", tool_allowlist=None),
                SimpleNamespace(name="research", tool_allowlist=["web_search", "web_fetch"]),
                SimpleNamespace(name="planner", tool_allowlist=[]),
            ],
        )

        await orch._critic_review("Проверь права агентов", "Ответ", {})

        audit = brain.last_messages[-1]["content"]
        self.assertIn('"executor": {"access_mode": "all_registered"', audit)
        self.assertIn('"allowed_tool_count": 3', audit)
        self.assertIn('"research": {"access_mode": "allowlist"', audit)
        self.assertIn('"allowed_tools": ["web_search"]', audit)
        self.assertIn('"planner": {"access_mode": "allowlist"', audit)

    async def test_critic_revision_keeps_original_answer_on_empty_revision(self):
        brain = FakeBrain(BrainReply(text="  "))
        orch = self.make_orchestrator(brain)

        revised = await orch._revise_after_critic("request", "original answer", "needs work")

        self.assertEqual(revised, "original answer")
        self.assertEqual(brain.last_schemas, [])


if __name__ == "__main__":
    unittest.main()
