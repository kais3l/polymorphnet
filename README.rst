**Polymophnet**

This "RL" Agent is specifically built on top of the pre-existing Cowrie Medium interaction honeypot...

- Files of Interest:
1. src/cowrie/shell/agent.py
2. src/cowrie/shell/honeypot.py

- Logs get stored in the var/log/cowrie directory

- Dashborad:
The Demo Dashboard's code is in the following repository: https://github.com/kais3l/Polymorphnet-Dashboard.git

- Suggestions for usage:
instead of cloning this repo, it would be better to for the original Cowrie honeypot repository and then add the three files (agent.py, honeypot.py which can replace the original honeypot.py in cowrie, and the dqn_cowrie_model.pth file that contains information related to the trained model's weights).

After that, you can simply follow the original cowrie setup guide to get the honeypot up and running.
