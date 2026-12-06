"""Exercise the scaffold's real offline contract, not unimplemented business logic."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from avito_worker.cli import main


class CliTests(unittest.TestCase):
    def test_doctor_is_offline_and_honest_about_scaffold(self):
        output = io.StringIO()
        with patch("socket.socket", side_effect=AssertionError("Unexpected network")):
            with redirect_stdout(output):
                result = main(["doctor"])
        payload = json.loads(output.getvalue())
        self.assertEqual(result, 0)
        self.assertFalse(payload["bot_implemented"])
        self.assertFalse(payload["network_used"])
        self.assertEqual(payload["status"], "scaffold")

    def test_default_command_does_not_start_bot(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main([]), 0)
        self.assertEqual(json.loads(output.getvalue())["status"], "scaffold")

    def test_bot_placeholder_returns_failure_not_fake_success(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["bot"]), 2)
        self.assertIn("not implemented", output.getvalue())


if __name__ == "__main__":
    unittest.main()
