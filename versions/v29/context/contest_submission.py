"""Route only C to its isolated implementation. The original A/B module is unmodified."""
from functools import lru_cache

TASKS = ('classification', 'regression')


def train(rnd):
    if rnd.dataset_key == 'C':
        from cfix import contest_submission, c_deadline
        # The SDK CLI owns the process. Preserve the r06 watchdog in that CLI;
        # never opt a caller embedding train() into process termination.
        import sys
        from pathlib import Path
        cli = sys.modules.get('__main__')
        c_deadline.cli_process = (getattr(cli, '__file__', None) is not None
                                  and Path(cli.__file__).resolve() == Path('/app/harness.py')
                                  and sys.argv[1:2] == ['train'])
    else:
        import contest_submission_ab as contest_submission
    return contest_submission.train(rnd)


@lru_cache(maxsize=4)
def _mounted_profile(root):
    # Without SDK context both B and C are regression. Read the mounted model,
    # not the sample content, model id, filename heuristics or previous rounds.
    import v4
    return v4.Model.load(v4.file_under(root, 'checkpoint.npz')).meta['profile']


def predict(sample, model_dir):
    key = sample.dataset_key
    if key is None and sample.task == 'regression':
        key = _mounted_profile(model_dir)
    if key == 'C':
        from cfix import contest_submission
    else:
        import contest_submission_ab as contest_submission
    return contest_submission.predict(sample, model_dir)
