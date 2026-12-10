from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

import httpx
from prompt_toolkit.application.current import set_app
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output import DummyOutput

from mikucli.cli_support.commands import handle_slash_command
from mikucli.codebase.embeddings import OllamaEmbeddingClient
from mikucli.codebase.service import CodebaseService
from mikucli.console import TerminalConsole
from mikucli.terminal_ui import ActivityBuffer, FullScreenTerminalUI, TuiOutputStream


class ActivityBufferTests(unittest.TestCase):
    def test_retains_only_the_configured_number_of_lines(self) -> None:
        activity = ActivityBuffer(max_lines=3)

        dropped = activity.append("one\ntwo\nthree\nfour\n")

        self.assertEqual(activity.text(), "two\nthree\nfour\n")
        self.assertEqual(dropped, len("one\n"))

    def test_partial_writes_form_one_rendered_line(self) -> None:
        activity = ActivityBuffer(max_lines=2)

        activity.append("hel")
        activity.append("lo\nworld")

        self.assertEqual(activity.text(), "hello\nworld")


class TuiOutputStreamTests(unittest.TestCase):
    def test_forwards_text_and_reports_the_written_length(self) -> None:
        writes: list[str] = []
        stream = TuiOutputStream(writes.append)

        written = stream.write("hello")

        self.assertEqual(written, 5)
        self.assertEqual(writes, ["hello"])


class FullScreenTerminalUITests(unittest.TestCase):
    def test_transcript_has_no_redundant_scrollbar_and_composer_refocuses_on_click(self) -> None:
        ui = FullScreenTerminalUI(
            prompt_label=lambda: "You: ",
            status_text=lambda: "Agent: idle",
            approval_text=lambda: "",
            is_busy=lambda: False,
            output=DummyOutput(),
        )

        self.assertEqual(ui.activity.window.right_margins, [])
        self.assertTrue(ui.composer.control.focus_on_click())

    def test_mouse_wheel_scrolls_continuously_to_top_of_wrapped_activity(self) -> None:
        async def exercise_scroll() -> None:
            ui = FullScreenTerminalUI(
                prompt_label=lambda: "You: ",
                status_text=lambda: "Agent: idle",
                approval_text=lambda: "",
                is_busy=lambda: False,
                output=DummyOutput(),
            )
            ui.append_output(
                "".join(f"line {line_number} {'x' * 120}\n" for line_number in range(100))
            )
            app = ui.application

            with set_app(app):
                app.renderer.render(app, app.layout)
                window = ui.activity.window
                previous_scroll = window.vertical_scroll
                self.assertGreater(previous_scroll, 0)

                while previous_scroll > 0:
                    window._scroll_up()
                    app.renderer.render(app, app.layout)
                    self.assertLess(window.vertical_scroll, previous_scroll)
                    previous_scroll = window.vertical_scroll

                self.assertEqual(window.render_info.first_visible_line(), 0)
                await app.cancel_and_wait_for_background_tasks()

        asyncio.run(exercise_scroll())

    def test_mouse_wheel_can_scroll_down_through_wrapped_activity(self) -> None:
        with create_pipe_input() as pipe_input:
            ui = FullScreenTerminalUI(
                prompt_label=lambda: "You: ",
                status_text=lambda: "Agent: idle",
                approval_text=lambda: "",
                is_busy=lambda: False,
                input=pipe_input,
                output=DummyOutput(),
            )
            ui.append_output(f"{'a' * 2_000}\n{'b' * 2_000}\n")
            pipe_input.send_bytes(b"\x1b[<64;5;5M")
            pipe_input.send_bytes(b"\x1b[<65;5;5M")
            pipe_input.send_text("/exit\r")

            action = ui.run(lambda prompt: "exit")

        self.assertEqual(action, "exit")
        self.assertEqual(ui.activity.window.vertical_scroll, 1)

    def test_clicking_composer_restores_focus_after_selecting_activity(self) -> None:
        prompts: list[str] = []

        def submit(prompt: str):
            prompts.append(prompt)
            return "exit"

        with create_pipe_input() as pipe_input:
            ui = FullScreenTerminalUI(
                prompt_label=lambda: "You: ",
                status_text=lambda: "Agent: idle",
                approval_text=lambda: "",
                is_busy=lambda: False,
                input=pipe_input,
                output=DummyOutput(),
            )
            # DummyOutput is 80x40. Click the activity, then the bottom-row
            # composer using xterm's SGR mouse protocol before typing.
            pipe_input.send_bytes(b"\x1b[<0;5;1M\x1b[<0;5;1m")
            pipe_input.send_bytes(b"\x1b[<0;5;40M\x1b[<0;5;40m")
            pipe_input.send_text("after selection\r")

            action = ui.run(submit)

        self.assertEqual(action, "exit")
        self.assertEqual(prompts, ["after selection"])

    def test_submitted_text_reaches_handler_and_exit_closes_application(self) -> None:
        prompts: list[str] = []

        def submit(prompt: str):
            prompts.append(prompt)
            return "exit" if prompt == "/exit" else "continue"

        with create_pipe_input() as pipe_input:
            ui = FullScreenTerminalUI(
                prompt_label=lambda: "You: ",
                status_text=lambda: "Agent: idle",
                approval_text=lambda: "",
                is_busy=lambda: False,
                input=pipe_input,
                output=DummyOutput(),
            )
            pipe_input.send_text("hello\r/exit\r")

            action = ui.run(submit)

        self.assertEqual(action, "exit")
        self.assertEqual(prompts, ["hello", "/exit"])
        self.assertIn("You: hello", ui.activity.text)

    def run_codebase_commands(self, response: httpx.Response) -> str:
        with tempfile.TemporaryDirectory() as tmp, create_pipe_input() as pipe_input:
            workspace = Path(tmp)
            (workspace / "README.md").write_text("Configuration reference", encoding="utf-8")
            client = OllamaEmbeddingClient(
                model="nomic-embed-text",
                base_url="http://ollama.test",
                transport=httpx.MockTransport(lambda _: response),
            )
            service = CodebaseService(
                workspace=workspace,
                embedding_provider="ollama",
                embedding_model=client.model,
                ollama_base_url=client.base_url,
                embedding_client=client,
            )
            console = TerminalConsole()
            ui = FullScreenTerminalUI(
                prompt_label=lambda: "You: ",
                status_text=lambda: "Agent: idle",
                approval_text=lambda: "",
                is_busy=lambda: False,
                input=pipe_input,
                output=DummyOutput(),
            )

            def submit(prompt: str):
                if prompt == "/exit":
                    return "exit"
                handle_slash_command(prompt, service, console)
                return "continue"

            pipe_input.send_text("/index\r/search configuration\r/exit\r")
            self.assertEqual(ui.run(submit), "exit")
            return ui.activity.text

    def test_index_and_search_render_results_in_fullscreen(self) -> None:
        transcript = self.run_codebase_commands(httpx.Response(200, json={"embeddings": [[1.0]]}))

        self.assertIn("Codebase Index ready: files=1 chunks=1", transcript)
        self.assertIn("1. README.md:1-1", transcript)
        self.assertIn("Configuration reference", transcript)

    def test_fullscreen_continues_after_embedding_and_missing_index_errors(self) -> None:
        transcript = self.run_codebase_commands(httpx.Response(403))

        self.assertIn("Ollama embedding service failed: Provider HTTP 403", transcript)
        self.assertIn("No Codebase Index exists. Run /index first.", transcript)

    def test_ctrl_c_dispatches_stop_while_busy(self) -> None:
        prompts: list[str] = []

        def submit(prompt: str):
            prompts.append(prompt)
            return "exit"

        with create_pipe_input() as pipe_input:
            ui = FullScreenTerminalUI(
                prompt_label=lambda: "You: ",
                status_text=lambda: "Agent: thinking",
                approval_text=lambda: "",
                is_busy=lambda: True,
                input=pipe_input,
                output=DummyOutput(),
            )
            pipe_input.send_bytes(b"\x03")

            action = ui.run(submit)

        self.assertEqual(action, "exit")
        self.assertEqual(prompts, ["/stop"])

    def test_alt_enter_inserts_a_newline_without_submitting(self) -> None:
        prompts: list[str] = []

        def submit(prompt: str):
            prompts.append(prompt)
            return "exit"

        with create_pipe_input() as pipe_input:
            ui = FullScreenTerminalUI(
                prompt_label=lambda: "You: ",
                status_text=lambda: "Agent: idle",
                approval_text=lambda: "",
                is_busy=lambda: False,
                input=pipe_input,
                output=DummyOutput(),
            )
            pipe_input.send_text("first")
            pipe_input.send_bytes(b"\x1b\r")
            pipe_input.send_text("second\r")

            action = ui.run(submit)

        self.assertEqual(action, "exit")
        self.assertEqual(prompts, ["first\nsecond"])


if __name__ == "__main__":
    unittest.main()
