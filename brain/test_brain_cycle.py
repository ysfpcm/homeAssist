import contextlib
import io
import json
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import ANY, MagicMock, Mock, call, patch

from brain import database
from brain import llm_client


ROOT = Path(__file__).resolve().parent.parent


def load_brain_cycle():
    modules = {}
    exports = {
        "speech_recognition": {"Recognizer": Mock},
        "ears_mouth.audio_interface": {
            name: Mock() for name in ("listen_and_transcribe", "speak", "WakeWordListener", "play_chime")
        },
        "brain.context_manager": {"get_home_context": Mock(), "get_live_traffic": Mock()},
        "arms.hardware_controller": {"execute_command": Mock()},
        "ears_mouth.messaging_client": {"TelegramBot": Mock()},
        "legs.legs_scheduler": {"ProactiveScheduler": Mock()},
        "eyes.eyes_interface": {
            name: Mock() for name in ("process_motion_event", "process_webcam_detection", "monitor_webcam_loop")
        },
    }
    for name, attributes in exports.items():
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        modules[name] = module
    with patch.dict(sys.modules, modules):
        return runpy.run_path(str(ROOT / "main.py"))["run_brain_cycle"]


class BrainCycleTests(unittest.TestCase):
    def test_telegram_conversations_are_isolated_by_chat(self):
        app = load_brain_cycle().__globals__
        requests = []

        def query(history, tools=None):
            requests.append([dict(message) for message in history])
            return {"role": "assistant", "content": "Acknowledged"}

        with patch.dict(app, {"get_home_context": Mock(return_value=""), "query_brain": query}):
            with patch.object(database, "get_active_notes", return_value=[]):
                app["process_telegram_message"]("First chat message", 101)
                app["process_telegram_message"]("Second chat message", 202)
                app["process_telegram_message"]("First chat follow-up", 101)

        self.assertEqual([message["content"] for message in requests[1][1:]], ["Second chat message"])
        self.assertEqual(
            [message["content"] for message in requests[2][1:]],
            ["First chat message", "Acknowledged", "First chat follow-up"],
        )

    def test_wake_word_listener_uses_configured_keyword(self):
        app = load_brain_cycle().__globals__
        listener_factory = Mock()
        replacements = {
            "WAKE_WORD": "custom_keyword",
            "sr": types.SimpleNamespace(Microphone=MagicMock()),
            "WakeWordListener": listener_factory,
        }
        with patch.dict(app, replacements), patch.object(database, "init_db"):
            with patch("builtins.input", side_effect=["y", "exit"]):
                with patch("threading.Thread"), contextlib.redirect_stdout(io.StringIO()):
                    app["main"]()

        listener_factory.assert_called_once_with(keyword="custom_keyword", callback=ANY)

    def test_malformed_model_tool_calls_do_not_crash_or_execute_partial_batch(self):
        run_brain_cycle = load_brain_cycle()
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"function": {"name": "save_note", "arguments": {
                    "category": "todo", "content": "Water the plants",
                }}},
                {},
            ],
        }
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({"message": message}).encode("utf-8")
        history = [{"role": "user", "content": "Remember to water the plants"}]
        with patch.dict(run_brain_cycle.__globals__, {"query_brain": llm_client.query_brain}):
            with patch.object(llm_client.urllib.request, "urlopen", return_value=response):
                with patch.object(database, "save_note") as save_note:
                    result = run_brain_cycle(history, tools=[{"type": "function"}])

        self.assertIn("invalid response", result)
        save_note.assert_not_called()
        self.assertEqual(history[-1]["content"], result)
        self.assertNotIn("tool_calls", history[-1])

    def test_wake_word_session_does_not_dismiss_partial_words(self):
        cases = (
            ("It's quite cold", "GoOdByE!"),
            ("The guest is exiting", "exit."),
            ("I'm quitting my job", "quit!"),
            ("Goodbyes are hard", "bye, Gemma"),
        )
        for transcription, dismissal in cases:
            with self.subTest(transcription=transcription):
                run_brain_cycle = load_brain_cycle()
                app = run_brain_cycle.__globals__
                listener = Mock()
                listener_factory = Mock(return_value=listener)
                transcribe = Mock(side_effect=[transcription, dismissal])
                process = Mock(return_value="Understood.")
                speak = Mock()
                replacements = {
                    "sr": types.SimpleNamespace(Microphone=MagicMock()),
                    "WakeWordListener": listener_factory,
                    "listen_and_transcribe": transcribe,
                    "process_message": process,
                    "speak": speak,
                }
                with patch.dict(app, replacements), patch.object(database, "init_db"):
                    with patch("builtins.input", side_effect=["y", "exit"]):
                        with patch("threading.Thread"), contextlib.redirect_stdout(io.StringIO()):
                            app["main"]()
                            speak.reset_mock()
                            listener_factory.call_args.kwargs["callback"]()

                process.assert_called_once_with(transcription, app["console_history"])
                self.assertEqual(transcribe.call_count, 2)
                self.assertEqual(speak.call_args_list, [call("Understood."), call("Goodbye!")])

    def test_history_trimming_drops_complete_old_tool_turn(self):
        run_brain_cycle = load_brain_cycle()
        process_message = run_brain_cycle.__globals__["process_message"]
        history = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "Old request"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "old", "function": {"name": "get_active_notes", "arguments": {}}}
            ]},
            {"role": "tool", "tool_call_id": "old", "name": "get_active_notes", "content": "[]"},
            {"role": "user", "content": "Please respond naturally to confirm what you did."},
            {"role": "assistant", "content": "No notes."},
        ]
        for number in range(5):
            history.extend([
                {"role": "user", "content": f"Question {number}"},
                {"role": "assistant", "content": f"Answer {number}"},
            ])

        query = Mock(return_value={"role": "assistant", "content": "Latest answer"})
        with patch.dict(run_brain_cycle.__globals__, {"query_brain": query, "get_home_context": Mock(return_value="")}):
            with patch.object(database, "get_active_notes", return_value=[]):
                self.assertEqual(process_message("Latest question", history), "Latest answer")

        self.assertEqual(history[1], {"role": "user", "content": "Question 0"})
        self.assertEqual(history[-2:], [
            {"role": "user", "content": "Latest question"},
            {"role": "assistant", "content": "Latest answer"},
        ])
        self.assertLessEqual(len(history), 16)

    def test_history_trimming_does_not_start_at_tool_confirmation(self):
        run_brain_cycle = load_brain_cycle()
        process_message = run_brain_cycle.__globals__["process_message"]
        call = {"id": "call_1", "function": {"name": "get_active_notes", "arguments": {}}}
        history = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "Old request"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "name": "get_active_notes", "content": "[]"},
            {"role": "user", "content": "Please respond naturally to confirm what you did."},
            {"role": "assistant", "content": "No notes."},
        ]
        for number in range(4):
            history.extend([
                {"role": "user", "content": f"Question {number}"},
                {"role": "assistant", "content": f"Answer {number}"},
            ])
        query = Mock(side_effect=[
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "assistant", "content": "Still no notes."},
        ])
        with patch.dict(run_brain_cycle.__globals__, {"query_brain": query, "get_home_context": Mock(return_value="")}):
            with patch.object(database, "get_active_notes", return_value=[]):
                self.assertEqual(process_message("Check again", history), "Still no notes.")

        self.assertEqual(history[1], {"role": "user", "content": "Question 0"})
        self.assertLessEqual(len(history), 16)

    def test_history_trimming_preserves_oversized_latest_tool_turn(self):
        run_brain_cycle = load_brain_cycle()
        process_message = run_brain_cycle.__globals__["process_message"]
        calls = [
            {"id": f"call_{number}", "function": {"name": "get_active_notes", "arguments": {}}}
            for number in range(14)
        ]
        query = Mock(side_effect=[
            {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "assistant", "content": "No notes."},
            {"role": "assistant", "content": "Hello."},
        ])
        history = [{"role": "system", "content": "system"}]
        with patch.dict(run_brain_cycle.__globals__, {"query_brain": query, "get_home_context": Mock(return_value="")}):
            with patch.object(database, "get_active_notes", return_value=[]):
                self.assertEqual(process_message("Check notes", history), "No notes.")

        self.assertEqual(history[1], {"role": "user", "content": "Check notes"})
        self.assertEqual(history[2]["tool_calls"], calls)
        self.assertEqual([message["tool_call_id"] for message in history[3:17]],
                         [call["id"] for call in calls])
        self.assertEqual(history[-1]["content"], "No notes.")
        with patch.dict(run_brain_cycle.__globals__, {"query_brain": query, "get_home_context": Mock(return_value="")}):
            with patch.object(database, "get_active_notes", return_value=[]):
                self.assertEqual(process_message("Hello", history), "Hello.")
        self.assertEqual(history[1:], [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hello."},
        ])

    def test_null_content_with_tool_call_executes_and_returns_response(self):
        run_brain_cycle = load_brain_cycle()
        tool_message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "function": {"name": "get_active_notes", "arguments": {}}}],
        }
        query = Mock(side_effect=[tool_message, {"role": "assistant", "content": "No notes."}])
        history = [{"role": "user", "content": "What are my notes?"}]
        with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
            with patch.object(database, "get_active_notes", return_value=[]) as get_notes:
                response = run_brain_cycle(history, tools=[{"type": "function"}])

        self.assertEqual(response, "No notes.")
        get_notes.assert_called_once_with(None)
        self.assertEqual(history[2]["tool_call_id"], "call_1")
        self.assertEqual(history[2]["content"], "No active notes found.")
        self.assertEqual(query.call_count, 2)

    def test_null_content_without_tool_calls_returns_empty_text(self):
        run_brain_cycle = load_brain_cycle()
        query = Mock(return_value={"role": "assistant", "content": None})
        with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
            self.assertEqual(run_brain_cycle([]), "")

    def test_null_followup_content_returns_empty_text(self):
        run_brain_cycle = load_brain_cycle()
        query = Mock(side_effect=[
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "function": {"name": "get_active_notes", "arguments": {}}}
            ]},
            {"role": "assistant", "content": None},
        ])
        with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
            with patch.object(database, "get_active_notes", return_value=[]):
                self.assertEqual(run_brain_cycle([], tools=[{"type": "function"}]), "")

    def test_json_fallback_still_responds(self):
        run_brain_cycle = load_brain_cycle()
        query = Mock(return_value={
            "role": "assistant",
            "content": '```json\n{"name": "respond_to_user", "parameters": {"response_text": "Hello"}}\n```',
        })
        with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
            self.assertEqual(run_brain_cycle([], tools=[{"type": "function"}]), "Hello")

    def test_invalid_response_text_returns_tool_error(self):
        for arguments in (None, "invalid", [], {}, {"response_text": None}, {"response_text": 42},
                          {"response_text": ["Hello"]}, {"response_text": "  "}):
            with self.subTest(arguments=arguments):
                run_brain_cycle = load_brain_cycle()
                query = Mock(side_effect=[
                    {"role": "assistant", "content": None, "tool_calls": [{
                        "id": "response_1", "function": {"name": "respond_to_user", "arguments": arguments},
                    }]},
                    {"role": "assistant", "content": "Please try again."},
                ])
                history = []
                with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
                    result = run_brain_cycle(history, tools=[{"type": "function"}])

                self.assertEqual(result, "Please try again.")
                self.assertEqual(history[1]["tool_call_id"], "response_1")
                self.assertIn("Error", history[1]["content"])
                self.assertEqual(query.call_count, 2)

    def test_invalid_json_fallback_response_text_returns_tool_error(self):
        run_brain_cycle = load_brain_cycle()
        query = Mock(side_effect=[
            {"role": "assistant", "content": '{"name": "respond_to_user", "parameters": {"response_text": null}}'},
            {"role": "assistant", "content": "Please try again."},
        ])
        history = []
        with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
            result = run_brain_cycle(history, tools=[{"type": "function"}])

        self.assertEqual(result, "Please try again.")
        self.assertEqual(history[1]["tool_call_id"], "call_fallback")
        self.assertIn("Error", history[1]["content"])

    def test_missing_response_arguments_return_tool_error(self):
        run_brain_cycle = load_brain_cycle()
        query = Mock(side_effect=[
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "response_1", "function": {"name": "respond_to_user"}},
            ]},
            {"role": "assistant", "content": "Please try again."},
        ])
        history = []
        with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
            result = run_brain_cycle(history, tools=[{"type": "function"}])

        self.assertEqual(result, "Please try again.")
        self.assertEqual(history[1]["tool_call_id"], "response_1")
        self.assertIn("Error", history[1]["content"])

    def test_invalid_response_does_not_skip_other_tool_calls(self):
        run_brain_cycle = load_brain_cycle()
        query = Mock(side_effect=[
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "response_1", "function": {"name": "respond_to_user", "arguments": {"response_text": None}}},
                {"id": "notes_1", "function": {"name": "get_active_notes", "arguments": {}}},
            ]},
            {"role": "assistant", "content": "There are no active notes."},
        ])
        history = []
        with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
            with patch.object(database, "get_active_notes", return_value=[]) as get_notes:
                result = run_brain_cycle(history, tools=[{"type": "function"}])

        get_notes.assert_called_once_with(None)
        self.assertEqual(result, "There are no active notes.")
        self.assertEqual([message["tool_call_id"] for message in history[1:3]], ["response_1", "notes_1"])
        self.assertIn("Error", history[1]["content"])
        self.assertEqual(history[2]["content"], "No active notes found.")

    def test_invalid_note_arguments_return_tool_error_without_saving(self):
        invalid_arguments = (
            None,
            "not an object",
            {"category": "todo"},
            {"content": "Water plants"},
            {"category": 42, "content": "Water plants"},
            {"category": "todo", "content": ["Water plants"]},
            {"category": "todo", "content": "Water plants", "target_person": 42},
            {"category": "todo", "content": "  "},
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(database, "DB_FILE", str(Path(directory) / "test.sqlite3")):
                database.init_db()
                for arguments in invalid_arguments:
                    with self.subTest(arguments=arguments):
                        run_brain_cycle = load_brain_cycle()
                        query = Mock(side_effect=[
                            {"role": "assistant", "content": None, "tool_calls": [{
                                "id": "note_1", "function": {"name": "save_note", "arguments": arguments},
                            }]},
                            {"role": "assistant", "content": "Please clarify the reminder."},
                        ])
                        history = []
                        with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
                            result = run_brain_cycle(history, tools=[{"type": "function"}])

                        self.assertEqual(result, "Please clarify the reminder.")
                        self.assertEqual(history[1]["tool_call_id"], "note_1")
                        self.assertIn("Error", history[1]["content"])
                        self.assertEqual(database.get_active_notes(), [])

    def test_valid_note_arguments_are_saved(self):
        run_brain_cycle = load_brain_cycle()
        query = Mock(side_effect=[
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "note_1", "function": {"name": "save_note", "arguments": {
                    "category": "todo", "content": "Water plants", "target_person": "Marc",
                }},
            }]},
            {"role": "assistant", "content": "Reminder saved."},
        ])
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(database, "DB_FILE", str(Path(directory) / "test.sqlite3")):
                database.init_db()
                history = []
                with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
                    result = run_brain_cycle(history, tools=[{"type": "function"}])
                notes = database.get_active_notes()

        self.assertEqual(result, "Reminder saved.")
        self.assertIn("saved successfully", history[1]["content"])
        self.assertEqual(len(notes), 1)
        self.assertEqual((notes[0]["category"], notes[0]["content"], notes[0]["target_person"]),
                         ("todo", "Water plants", "Marc"))

    def test_invalid_tool_arguments_return_errors_and_continue(self):
        cases = {
            "execute_smart_home_command": (None, "invalid", {}, {"command": 42}, {"command": "  "}),
            "check_traffic": (None, [], {}, {"destination": 42}, {"destination": "  "}),
            "get_active_notes": (None, "invalid", {"target_person": 42}),
            "query_recent_events": (None, [], {"limit": "invalid"}, {"limit": True}, {"limit": -1}),
        }
        for name, invalid_arguments in cases.items():
            for arguments in invalid_arguments:
                with self.subTest(name=name, arguments=arguments):
                    run_brain_cycle = load_brain_cycle()
                    query = Mock(side_effect=[
                        {"role": "assistant", "content": None, "tool_calls": [
                            {"id": "invalid", "function": {"name": name, "arguments": arguments}},
                            {"id": "valid", "function": {"name": "get_active_notes", "arguments": {}}},
                        ]},
                        {"role": "assistant", "content": "Please clarify."},
                    ])
                    history = []
                    with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
                        with patch.object(database, "get_active_notes", return_value=[]) as get_notes:
                            with patch.object(database, "get_recent_events") as get_events:
                                with patch("threading.Thread") as thread:
                                    result = run_brain_cycle(history, tools=[{"type": "function"}])

                    self.assertEqual(result, "Please clarify.")
                    self.assertEqual(history[1]["tool_call_id"], "invalid")
                    self.assertIn("Error", history[1]["content"])
                    self.assertEqual(history[2]["content"], "No active notes found.")
                    get_notes.assert_called_once_with(None)
                    get_events.assert_not_called()
                    thread.assert_not_called()
                    run_brain_cycle.__globals__["get_live_traffic"].assert_not_called()

    def test_invalid_json_fallback_arguments_return_tool_error(self):
        for arguments in ("null", "[]", '""', "[1]"):
            with self.subTest(arguments=arguments):
                run_brain_cycle = load_brain_cycle()
                query = Mock(side_effect=[
                    {"role": "assistant", "content":
                        '{"name": "query_recent_events", "parameters": ' + arguments + '}'},
                    {"role": "assistant", "content": "Please clarify."},
                ])
                history = []
                with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
                    with patch.object(database, "get_recent_events") as get_events:
                        result = run_brain_cycle(history, tools=[{"type": "function"}])

                self.assertEqual(result, "Please clarify.")
                self.assertEqual(history[1]["tool_call_id"], "call_fallback")
                self.assertIn("Error", history[1]["content"])
                get_events.assert_not_called()

    def test_valid_tool_arguments_and_defaults_are_forwarded(self):
        run_brain_cycle = load_brain_cycle()
        run_brain_cycle.__globals__["get_live_traffic"].return_value = "Clear traffic."
        query = Mock(side_effect=[
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "traffic", "function": {"name": "check_traffic", "arguments": {"destination": "Home"}}},
                {"id": "notes", "function": {"name": "get_active_notes", "arguments": {"target_person": "Marc"}}},
                {"id": "events", "function": {"name": "query_recent_events", "arguments": {}}},
                {"id": "no_events", "function": {"name": "query_recent_events", "arguments": {"limit": 0}}},
                {"id": "command", "function": {"name": "execute_smart_home_command", "arguments": {"command": "turn_on_lights"}}},
            ]},
            {"role": "assistant", "content": "Done."},
        ])
        history = []
        with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
            with patch.object(database, "get_active_notes", return_value=[]) as get_notes:
                with patch.object(database, "get_recent_events", return_value=[]) as get_events:
                    with patch("threading.Thread") as thread:
                        result = run_brain_cycle(history, tools=[{"type": "function"}])

        self.assertEqual(result, "Done.")
        run_brain_cycle.__globals__["get_live_traffic"].assert_called_once_with("Home")
        get_notes.assert_called_once_with("Marc")
        self.assertEqual(get_events.call_args_list, [call(10), call(0)])
        thread.assert_called_once_with(target=run_brain_cycle.__globals__["execute_command"],
                                       args=("turn_on_lights",), daemon=True)
        thread.return_value.start.assert_called_once_with()

    def test_scheduler_without_tools_never_executes_model_tool_calls(self):
        raw_call = '{"name": "save_note", "parameters": {"category": "reminder", "content": "test"}}'
        messages = (
            {"role": "assistant", "content": raw_call},
            {"role": "assistant", "content": "Welcome home.", "tool_calls": [
                {"id": "call_1", "function": {"name": "save_note", "arguments": {
                    "category": "reminder", "content": "test",
                }}},
            ]},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_2", "function": {"name": "save_note", "arguments": {
                    "category": "reminder", "content": "test",
                }}},
            ]},
        )
        for message in messages:
            with self.subTest(message=message):
                run_brain_cycle = load_brain_cycle()
                scheduler_query = run_brain_cycle.__globals__["scheduler_brain_query"]
                query = Mock(side_effect=[message.copy(), {"role": "assistant", "content": "Saved."}])
                history = [{"role": "user", "content": "Welcome someone home."}]
                with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
                    with patch.object(database, "save_note", return_value=42) as save_note:
                        result = scheduler_query(history, trigger_tools=False)

                save_note.assert_not_called()
                query.assert_called_once_with(history, tools=None)
                self.assertEqual(result, message["content"] or "")
                self.assertNotIn("tool_calls", history[-1])
                self.assertEqual(len(history), 2)

    def test_empty_tool_list_disables_tool_execution(self):
        run_brain_cycle = load_brain_cycle()
        query = Mock(return_value={
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "function": {"name": "get_active_notes", "arguments": {}}}],
        })
        history = []
        with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
            with patch.object(database, "get_active_notes") as get_notes:
                self.assertEqual(run_brain_cycle(history, tools=[]), "")

        get_notes.assert_not_called()
        query.assert_called_once_with(history, tools=[])
        self.assertNotIn("tool_calls", history[-1])

    def test_response_tool_does_not_skip_other_tool_calls(self):
        response_call = {
            "id": "response_1",
            "function": {"name": "respond_to_user", "arguments": {"response_text": "I'll remember that."}},
        }
        save_call = {
            "id": "save_1",
            "function": {"name": "save_note", "arguments": {
                "category": "reminder", "target_person": None, "content": "Water the plants",
            }},
        }
        for calls in ([response_call, save_call], [save_call, response_call]):
            with self.subTest(first=calls[0]["id"]):
                run_brain_cycle = load_brain_cycle()
                query = Mock(side_effect=[
                    {"role": "assistant", "content": None, "tool_calls": calls},
                    {"role": "assistant", "content": "I've saved your reminder."},
                ])
                history = []
                with patch.dict(run_brain_cycle.__globals__, {"query_brain": query}):
                    with patch.object(database, "save_note", return_value=42) as save_note:
                        response = run_brain_cycle(history, tools=[{"type": "function"}])

                save_note.assert_called_once_with("reminder", None, "Water the plants")
                self.assertEqual(response, "I've saved your reminder.")
                self.assertEqual(query.call_count, 2)
                self.assertEqual(history[0]["tool_calls"], calls)
                self.assertEqual([message["tool_call_id"] for message in history[1:3]],
                                 [call["id"] for call in calls])
                tool_results = {message["tool_call_id"]: message["content"] for message in history[1:3]}
                self.assertEqual(tool_results["response_1"], "I'll remember that.")
                self.assertEqual(tool_results["save_1"], "Note saved successfully with ID 42.")


if __name__ == "__main__":
    unittest.main()
