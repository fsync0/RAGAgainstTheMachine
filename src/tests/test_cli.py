"""Tests for CLI-level error handling."""

from contextlib import redirect_stderr
from io import StringIO
import unittest
from unittest.mock import patch

from src.cli import main


class CliMainTest(unittest.TestCase):
    """Check that expected CLI errors are reported with nonzero exits."""

    def test_main_reports_keyboard_interrupt(self) -> None:
        """Report cancellation and exit unsuccessfully."""
        stderr = StringIO()
        with (
            patch(
                "src.cli.fire.Fire",
                side_effect=KeyboardInterrupt,
            ),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            main()

        self.assertEqual(raised.exception.code, 1)
        self.assertIn("KeyboardInterrupt", stderr.getvalue())

    def test_main_reports_os_error(self) -> None:
        """Report the OS error class and message, then exit unsuccessfully."""
        stderr = StringIO()
        with (
            patch(
                "src.cli.fire.Fire",
                side_effect=OSError("disk unavailable"),
            ),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            main()

        self.assertEqual(raised.exception.code, 1)
        self.assertIn("OSError", stderr.getvalue())
