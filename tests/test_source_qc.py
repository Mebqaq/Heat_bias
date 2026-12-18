import tempfile
from pathlib import Path
import unittest
import numpy as np
from heat_bias.source_qc import accepted_hours, read_policy


class SourceQualityPolicy(unittest.TestCase):
    def test_utc_day_exclusion_respects_local_year_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'quality.toml'
            path.write_text('schema_version=1\nstudy_id="heat_identification_v3"\nexcluded_utc_days=["2021-12-31"]\n', encoding='utf-8')
            policy = read_policy(path)
            utc = np.arange(np.datetime64('2021-12-30T23', 'h'), np.datetime64('2022-01-01T01', 'h'), np.timedelta64(1, 'h'))
            accepted = accepted_hours(utc.astype(np.int64), policy)
            self.assertEqual(int((~accepted).sum()), 24)
            self.assertTrue(accepted[0] and accepted[-1])
            local = utc + np.timedelta64(8, 'h')
            self.assertEqual(int(((local.astype('datetime64[Y]') == np.datetime64('2021')) & ~accepted).sum()), 16)
            self.assertEqual(int(((local.astype('datetime64[Y]') == np.datetime64('2022')) & ~accepted).sum()), 8)

    def test_duplicates_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'quality.toml'
            path.write_text('schema_version=1\nstudy_id="heat_identification_v3"\nexcluded_utc_days=["2021-12-31","2021-12-31"]\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                read_policy(path)


if __name__ == '__main__':
    unittest.main()
