"""Validate non-preemption from simulator-owned native-action audit records."""

EXECUTION = "atomic_action_latest_pending_v1"


def validate_atomic_audit(audit):
    contract = audit["execution_contract"]
    if (contract.get("interpolation_execution") != EXECUTION
            or contract.get("discarded_pending_ticks") != 0):
        raise ValueError("native interpolation is not atomic")
    commands = contract["commands"]
    total = 0
    previous = None
    for command in commands:
        count = command.get("native_interpolation_ticks")
        executed = command.get("executed_interpolation_ticks")
        start = command.get("start_physics_step")
        if (type(count) is not int or count <= 0 or type(executed) is not int
                or not 0 <= executed <= count or type(start) is not int or start < 0
                or command.get("discarded_previous_ticks") != 0):
            raise ValueError("invalid atomic interpolation record")
        if previous is not None:
            if (previous["executed_interpolation_ticks"] != previous["native_interpolation_ticks"]
                    or start < previous["start_physics_step"] + previous["native_interpolation_ticks"]):
                raise ValueError("new action interrupted native interpolation")
        total += executed
        previous = command
    if total != contract.get("native_physics_ticks"):
        raise ValueError("native interpolation execution count mismatch")


def validate_chunk_audit(audit):
    contract = audit['execution_contract']
    execution = contract.get('chunk_execution') or {}
    if execution.get('mode') != 'native_chunk_boundary_replace_v1' or not execution.get('enabled'):
        raise ValueError('missing simulator-owned chunk execution')
    history = execution.get('history')
    if not isinstance(history,list) or not history:
        raise ValueError('missing native chunk history')
    records = {r['plan_id']:r for r in history}
    if len(records) != len(history):
        raise ValueError('native chunk plan identity reused')
    commands = contract['commands']
    if [c['command_seq'] for c in commands] != sorted({c['command_seq'] for c in commands}):
        raise ValueError('native chunk command sequences are not strictly ordered')
    plans = {e['plan_id']:e['groups'] for e in audit['manimux_events'] if e['kind']=='plan_committed'}
    for record in history:
        rows = [c for c in commands if c['plan_id'] == record['plan_id']]
        if (len(rows) != record['started']
                or [c['command_seq'] for c in rows] != list(range(record['first_command_seq'],
                    record['first_command_seq']+record['started']))
                or sum(c['executed_interpolation_ticks']==c['native_interpolation_ticks'] for c in rows) != record['completed']):
            raise ValueError('native action chunk skipped or reordered a row')
        for index,command in enumerate(rows):
            if any(list(values) != list(plans[record['plan_id']][group][index])
                   for group,values in command['groups'].items()):
                raise ValueError('native chunk action differs from its original indexed policy row')
        if record['status'] == 'completed' and record['completed'] != record['action_count']:
            raise ValueError('chunk completed before its last interpolation')
        if record['status'] in {'superseded','superseded_pending'} and record['discarded_unstarted'] != record['action_count']-record['started']:
            raise ValueError('chunk replacement accounting mismatch')
    if any(c['plan_id'] not in records for c in commands):
        raise ValueError('native action outside the submitted chunks')
    committed = {e['request_seq']:e['plan_id'] for e in audit['manimux_events'] if e['kind']=='plan_committed'}
    for event in (e for e in audit['manimux_events'] if e['kind']=='inference_submitted'):
        progress = event.get('execution_before_inference') or {}
        feedback = progress.get('feedback') or {}
        if progress.get('busy') is not False or type(feedback.get('physics_step_id')) is not int:
            raise ValueError('serial inference lacks idle physical execution feedback')
        previous = [seq for seq in committed if seq < event['request_seq']]
        if previous:
            plan_id = committed[max(previous)]
            record = records[plan_id]
            if (progress.get('last_completed_plan_id') != plan_id or record['status']!='completed'
                    or event['input_snapshot_ts'] < record['completed_sim_ts'] - 1e-9
                    or feedback.get('interpolation_tick') != 10 or feedback.get('action_completed') is not True):
                raise ValueError('serial inference started before the previous chunk physically completed')
