"""Tests of choosing a phone. Uses a copy of CONFIG and a pretend ADB, so nothing real changes."""
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AUTOMATION")]
from adb_controller import adb  # noqa: E402
from connection_manager import phones, session  # noqa: E402


class PhonesTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        config = Path(folder.name) / "CONFIG"
        shutil.copytree(ROOT / "CONFIG", config)
        self.cable = {}
        for target, name, value in ((adb, "CONFIG", config), (phones, "CONFIG", config),
                                    (session, "PERMISSION", config / "p.json"),
                                    (session, "BRIDGE_STATUS", config / "b.json"),
                                    (adb.Adb, "raw", lambda _, *args, **kw: self.answer(args))):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        phones.select("note20_ultra")

    def answer(self, args):
        if args[0] == "devices":
            out = "List of devices attached\n" + "".join(f"{s}\t{state}\n" for s, (state, _) in self.cable.items())
        else:
            out = self.cable[args[1]][1]
        return SimpleNamespace(stdout=out.encode(), stderr=b"", returncode=0)

    def test_each_phone_is_recognised_and_remembered(self):
        for phone, model in (("note20_ultra", "SM-N986U"), ("note20", "SM-N981B"),
                             ("note10", "SM-N970F"), ("note10_plus", "SM-N975F")):
            phones.select(phone)
            self.cable = {"ABC" + phone: ("device", model)}
            self.assertEqual(adb.Adb().check(), model)
            self.assertEqual(adb.load_config("device_config.json")["serial"], "ABC" + phone)

    def test_wrong_phone_is_refused(self):
        phones.select("note10")
        self.cable = {"X": ("device", "SM-N986U")}
        with self.assertRaisesRegex(adb.PhoneError, "You chose Samsung Galaxy Note10, but"):
            adb.Adb().check()

    def test_missing_unauthorized_and_double(self):
        phones.select("note20")
        with self.assertRaisesRegex(adb.PhoneError, "not connected"):
            adb.Adb().foreground()  # must explain, not crash
        with self.assertRaisesRegex(adb.PhoneError, "not connected"):
            adb.Adb().check()
        self.cable = {"X": ("unauthorized", "")}
        with self.assertRaisesRegex(adb.PhoneError, "tap Allow"):
            adb.Adb().check()
        self.cable = {"X": ("device", "SM-N980F"), "Y": ("device", "SM-N981B")}
        with self.assertRaisesRegex(adb.PhoneError, "Two"):
            adb.Adb().check()

    def test_buttons_stay_with_their_phone(self):
        controls = adb.load_config("control_mapping.json")
        controls["controls"]["pass"] = {"x": .9, "y": .8}
        adb.save_config("control_mapping.json", controls)
        phones.select("note10")
        self.assertIsNone(adb.load_config("control_mapping.json")["controls"]["pass"])
        phones.select("note20_ultra")
        self.assertEqual(adb.load_config("control_mapping.json")["controls"]["pass"], {"x": .9, "y": .8})

    def test_no_change_while_claude_is_connected(self):
        session.BRIDGE_STATUS.write_text(f'{{"time": {time.time()}}}', encoding="utf-8")
        self.assertRaises(adb.PhoneError, phones.select, "note10")
        self.assertEqual(phones.selected(), "note20_ultra")


if __name__ == "__main__":
    unittest.main()
