"""Contracts for the opt-in VF measurement worker."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from vf.probe import Probe, decision, load_geometry
from vf.providers import FieldWrapper
from vf.worker import serve


class ProbeTests(unittest.TestCase):
    def test_glb_instances_are_in_code_axes(self):
        with tempfile.TemporaryDirectory() as td:
            scene = trimesh.Scene()
            scene.add_geometry(trimesh.creation.box(), node_name='left', geom_name='box')
            scene.graph.update(frame_to='right', geometry='box',
                               matrix=trimesh.transformations.translation_matrix([2, 3, 4]))
            file = Path(td)/'scene.glb'
            scene.export(file)
            mesh, names = load_geometry(file, 'Z')
            self.assertEqual(set(names), {'left', 'right'})
            np.testing.assert_allclose(mesh.bounds, [[-.5, -4.5, -.5], [2.5, .5, 3.5]])

    def test_disagreement_and_marginal_gains(self):
        self.assertEqual(decision({'base': [1, 1], 'x': [.7, 1.1]}, None)['abstain'], 'pose_disagreement')
        self.assertEqual(decision({'base': [1, 1], 'x': [.7, .99]}, None)['abstain'], 'small_gain')
        self.assertIsNone(decision({'base': [1], 'x': [.6]}, 'poor_fit')['suggestion'])

    def test_frame_reuse_reverse_coverage_and_query_limits(self):
        # An analytic cube isolates worker behavior from the optimizer's noise.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            draft = root / 'draft.stl'
            box = trimesh.creation.box()
            box.export(root/'full.stl')
            partial = box.copy()
            partial.update_faces(partial.face_normals[:, 2] < .5)
            partial.export(draft)
            field = FieldWrapper('private_target', lambda p: np.zeros_like(p),
                                 lambda p: np.abs(np.max(abs(p), axis=1)-.5), .03125,
                                 metadata={'path': 'secret_directory'})
            reg = dict(poses=[(1., np.eye(3), np.zeros(3))], poor_fit=False, ambiguous_conflict=False)
            anchors = np.tile([[0., 0., .5]], (100, 1))
            with patch('vf.probe.blind_sim3_align', return_value=reg) as align, \
                 patch('vf.probe.extract_field_sinks', return_value=anchors):
                probe = Probe(field, draft)
                info = probe.inspect(frame=probe.frame, sections=[dict(axis='Z', through=[0, 0, 0])])
                self.assertEqual(info['sections'][0]['draft'], [-.5])
                self.assertEqual(len(info['sections'][0]['field_ranges']), 2)
                self.assertEqual(info['regions'][0]['kind'], 'gap')
                reqs = [dict(op='compare', frame=probe.frame, candidates={'fixed': 'full.stl'}),
                        dict(op='inspect', frame='other'),
                        dict(op='inspect', frame=probe.frame, sections=[{}]*8),
                        dict(op='compare', frame=probe.frame, candidates={'bad': '../outside.glb'}),
                        dict(op='compare', frame=probe.frame, candidates={str(i): 'full.stl' for i in range(8)})]
                out = io.StringIO()
                serve(probe, root, map(json.dumps, reqs), out)
                align.assert_called_once()
                _, comparison, *errors = map(json.loads, out.getvalue().splitlines())
                self.assertEqual(comparison['suggestion'], 'fixed')
                self.assertTrue(all('error' in row for row in errors))
                for private in ('private_target', 'secret_directory', str(root)):
                    self.assertNotIn(private, out.getvalue())
