'''
This is HSVA's powering predicition program (PPP) to determine the required
propulsion power in equilibrium condition and 6 Degrees of freedom of
a ship in a given environmental condition such as wind, waves and
current. Aimed at wind assisted propulsion concepts.

# contributors
 - Jörg Brunswig [JB]
 - Jörn Kröger [JK]
 - Jan Lassen [JL]
 - Manasés Tello Ruiz [MTR]
 - Thomas Klemme [TKL]

# changelog
09/2020    initial version [JB,JK,JL]
'''

# The program logic lives in ppp.py. This file only remains so that
# "python main.py config.xml" keeps working; it runs exactly the same as
# "python ppp.py config.xml".
import ppp

if __name__ == "__main__":
    ppp.main()
