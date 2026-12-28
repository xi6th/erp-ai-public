"""The ERP agents: one read-only specialist per ERPNext module, and a router that assigns tasks to them.

Served when AGENT_PROFILE=erp (see profile.py).

    modules.py       the module specs (id, label, routing words, role text) and the named periods
    orchestrator.py  plan(): keyword routing of a task to modules; dispatch(): run them in parallel
    fast.py          no-model answers for plain sales / profit-and-loss questions

There is no data access here. The tools are declared and run by the ERP site that asks (agent/remote.py), so this
service holds no database login and one service can serve many sites. Nothing here can change ERP data.
"""
