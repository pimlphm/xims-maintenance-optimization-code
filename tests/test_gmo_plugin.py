import json
import unittest
from pathlib import Path

from gmo_plugin import PLUGIN_METADATA, create_plugin, register_plugin


class GmoPluginTests(unittest.TestCase):
    def test_manifest_matches_runtime_metadata(self):
        manifest = json.loads(Path("plugin_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["id"], PLUGIN_METADATA["id"])
        self.assertEqual(manifest["version"], PLUGIN_METADATA["version"])
        self.assertEqual(manifest["api_version"], PLUGIN_METADATA["api_version"])

    def test_default_scenario_recommends_preventive(self):
        result = create_plugin().evaluate()
        self.assertEqual(result["recommendation"]["key"], "preventive")
        self.assertEqual(result["risk"]["band"], "elevated")
        self.assertEqual(len(result["ranked_alternatives"]), 4)

    def test_critical_scenario_recommends_replacement(self):
        result = create_plugin().evaluate(
            {
                "health": 0.18,
                "degradation": 0.9,
                "anomaly": 0.9,
                "failureCost": 120,
                "downtimeCost": 45,
                "inspectionCost": 10,
                "preventiveCost": 58,
                "replacementCost": 38,
            }
        )
        self.assertEqual(result["recommendation"]["key"], "replace")
        self.assertEqual(result["risk"]["band"], "critical")

    def test_registers_with_mapping_registry(self):
        registry = {}
        register_plugin(registry)
        factory = registry["org.xims.gmo.maintenance-decision"]
        self.assertEqual(factory().describe()["api_version"], "1.0")

    def test_rejects_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "health"):
            create_plugin().evaluate({"health": "not-a-number"})
        with self.assertRaisesRegex(ValueError, "failureCost"):
            create_plugin().evaluate({"failureCost": -1})


if __name__ == "__main__":
    unittest.main()
