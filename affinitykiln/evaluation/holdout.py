"""Split one known item per eligible user without changing catalog identities."""
def leave_last(events):
    last={}
    for index,e in enumerate(events): last[e.user]=index
    eligible={u for u in last if len({e.item for e in events if e.user==u})>1}
    held={u:events[last[u]].item for u in eligible}
    return tuple(e for e in events if held.get(e.user)!=e.item),held

