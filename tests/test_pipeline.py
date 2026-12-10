"""Regression checks use a scripted backend, without producing experiment data."""
import copy
import json
import unittest

from src import agent, baseline
from src.paper_loader import load_paper, render_blocks
from src.retrieval import retrieve
from src.validation import ROOT, read_jsonl, validate_prediction
from scripts.score import score
from src.llm import output_schema


class ScriptedModel:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def ask(self, system, user, stage, trace):
        self.calls.append((stage, user))
        trace.append({'stage': stage})
        return next(self.replies)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.item = read_jsonl(ROOT / 'data/submission/inputs.jsonl')[0]
        self.paper = load_paper(self.item)
        self.prediction = {
            'instance_id': self.item['instance_id'], 'verdict': 'insufficient',
            'confidence': 0.3, 'predicted_eids': [], 'issue_tags': [],
            'rationale_short': 'Scripted test response.',
        }

    def test_baseline_sends_every_block_including_last_table(self):
        model = ScriptedModel([self.prediction])
        baseline.run(self.item, self.paper, model, [])
        self.assertEqual(len(model.calls), 1)
        self.assertIn(render_blocks(self.paper['blocks']), model.calls[0][1])
        self.assertNotIn('source_location', model.calls[0][1])

    def test_every_real_paper_and_evidence_reference_is_loadable(self):
        inputs = read_jsonl(ROOT / 'data/submission/inputs.jsonl')
        manual = {r['instance_id']: r for r in read_jsonl(ROOT / 'data/submission/manual.jsonl')}
        for item in inputs:
            paper = load_paper(item)
            self.assertTrue(set(manual[item['instance_id']]['supporting_eids']) <= {b['bid'] for b in paper['blocks']})

    def test_agent_retrieves_again_and_checks_verdict(self):
        model = ScriptedModel([{'queries': ['Brier score calibration limitations']}, self.prediction, self.prediction])
        trace = []
        agent.run(self.item, self.paper, model, trace, top_k=2)
        self.assertEqual([x[0] for x in model.calls], ['search_plan', 'draft_verdict', 'self_check'])
        self.assertEqual(trace[1]['queries'], ['Brier score calibration limitations'])
        self.assertEqual(trace[1]['total_article_blocks'], len(self.paper['blocks']))

    def test_missing_and_cross_article_evidence_are_rejected(self):
        result = {**self.prediction, 'predicted_eids': ['b9999']}
        with self.assertRaises(ValueError):
            validate_prediction(result, self.item, self.paper['blocks'])
        result = {**self.prediction, 'instance_id': 'p48_01'}
        with self.assertRaises(ValueError):
            validate_prediction(result, self.item, self.paper['blocks'])

    def test_search_keeps_complete_table(self):
        table = next(b for b in self.paper['blocks'] if b['kind'] == 'table')
        rows = retrieve(self.paper, [table['text']], top_k=1)
        self.assertIn(table, rows)

    def test_missing_prediction_counts_as_wrong(self):
        gold = [{'instance_id': 'a', 'verdict': 'warranted', 'supporting_eids': ['b1']},
                {'instance_id': 'b', 'verdict': 'overclaimed', 'supporting_eids': ['b2']}]
        result = score(gold, [{'instance_id': 'a', 'verdict': 'warranted', 'predicted_eids': ['b1']}])
        self.assertEqual(result['accuracy_all_claims'], 0.5)
        self.assertEqual(result['mean_evidence_set_f1'], 0.5)

    def test_decoding_constraints_use_only_claim_id_and_available_evidence(self):
        schema = output_schema('draft_verdict', 'Instance ID: p30_01\n[b0001] table\ntext\n[b0002] text')
        self.assertEqual(schema['properties']['instance_id']['enum'], ['p30_01'])
        self.assertEqual(schema['properties']['predicted_eids']['items']['enum'], ['b0001', 'b0002'])
        self.assertEqual(schema['properties']['verdict']['enum'], ['warranted', 'overclaimed', 'contradicted', 'insufficient'])


if __name__ == '__main__':
    unittest.main()
