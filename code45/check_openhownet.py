from __future__ import annotations

"""Quick check: OpenHowNet install + data download.

Run from project root:
  python -m code45.check_openhownet
"""

import OpenHowNet

print('OpenHowNet imported.')
print('Calling OpenHowNet.download() ...')
OpenHowNet.download()
print('Download done.')

hownet = OpenHowNet.HowNetDict()
print('Initialized HowNetDict.')

senses = hownet.get_sense('苹果')
print('Senses for 苹果:', len(senses))
if senses:
    print('Example:', senses[0])
