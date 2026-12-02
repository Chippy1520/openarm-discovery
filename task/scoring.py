"""Reference scoring of normalized S1 evidence, not a simulator adapter."""


def score(contract, trial, samples):
    """Return the first applicable failure label, or None for success."""
    flags = set(contract['scoring']['sample_fields']) - {'t_ms'}
    if not _valid_trace(trial, samples, flags):
        return 'invalid_trace'
    if trial['nonphysical_intervention']:
        return 'nonphysical_intervention'
    if trial['attempt_index'] != 0 or trial['assisted']:
        return 'not_unassisted_first_attempt'
    for safety_flag in ('forbidden_contact', 'carton_displaced'):
        if any(sample[safety_flag] for sample in samples):
            return safety_flag

    lifted = transported = released = was_retained = False
    dwell_start = None
    for sample in samples:
        retained = sample['held'] or sample['attached']
        if sample['held']:
            if lifted and sample['transported']:
                transported = True
            lifted = lifted or sample['lifted']
        if not retained and was_retained and transported:
            released = True
        was_retained = retained

        if released and not retained and sample['fully_inside'] and sample['settled']:
            if dwell_start is None:
                dwell_start = sample['t_ms']
        else:
            dwell_start = None

    if not lifted:
        return 'not_lifted'
    if not transported:
        return 'not_transported'
    if not released or was_retained:
        return 'not_released'
    final = samples[-1]
    if not final['fully_inside']:
        return 'not_fully_inside'
    if dwell_start is None or final['t_ms'] - dwell_start < contract['scoring']['settle_dwell_ms']:
        return 'not_settled'
    if not final['hand_withdrawn']:
        return 'hand_not_withdrawn'
    return None


def _valid_trace(trial, samples, flags):
    if any(type(trial.get(key)) is not bool for key in ('assisted', 'nonphysical_intervention')):
        return False
    if any(type(trial.get(key)) is not int for key in ('attempt_index', 'end_ms', 'max_sample_gap_ms')):
        return False
    if trial['attempt_index'] < 0 or trial['end_ms'] <= 0 or trial['max_sample_gap_ms'] <= 0:
        return False
    if not samples:
        return False
    previous = None
    for sample in samples:
        time = sample.get('t_ms')
        if type(time) is not int or any(type(sample.get(flag)) is not bool for flag in flags):
            return False
        if previous is None:
            if time != 0:
                return False
        elif not 0 < time - previous <= trial['max_sample_gap_ms']:
            return False
        previous = time
    return previous == trial['end_ms']
