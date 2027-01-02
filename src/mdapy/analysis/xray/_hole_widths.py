# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The widths of the holes that X-rays leave in the K and L shells, read by
mdapy.analysis.xray.EXAFS.

WIDTHS: for each edge, atomic numbers and the full widths in eV, between which the
logarithm of the width is linear. The table of the routine setgam of FEFF8L
(github.com/feff/feff85exafs), which names as its source graphs of K. Rahkonen and
K. Krause, Atomic Data and Nuclear Data Tables 14, 2 (1974).

Based on or developed using Distribution: FEFF8.5L Copyright (c) [2013] University
of Washington. Distributed under this notice:

    Distribution:  FEFF8.5L
    Copyright (c) [2013] University of Washington

    This software was prepared in part with US Government Funding under DOE
    contract DE-FG03-97ER45623.

    Redistribution and use of this Distribution in source and binary formats, with
    or without modification is permitted, provided the following conditions are met:

    Redistributions must retain the above notices and the following list of
    conditions and disclaimer;

    Modified versions carry the marking
        "Based on or developed using Distribution: FEFF8.5L
         Copyright (c) [2013] University of Washington"

    Recipient acknowledges the right of the University of Washington to prepare uses
    of this Distribution and its modifications that may be substantially similar or
    functionally equivalent to Recipient-prepared modifications.

    Recipient and anyone obtaining access to the Distribution through recipient's
    actions accept all risk associated with possession and use of the Distribution.

    THIS SOFTWARE IS PROVIDED ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES,
    INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
    FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE UNIVERSITY
    OF WASHINGTON OR CONTRIBUTORS TO THE DISTRIBUTION BE LIABLE FOR ANY DIRECT,
    INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
    BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
    DATA, OR REVENUE; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
    LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
    OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
    OF THE POSSIBILITY OF SUCH DAMAGE."""

WIDTHS = {
    "K": (
        (1, 10, 20, 40, 50, 60, 80, 95),
        (0.02, 0.28, 0.75, 4.8, 10.5, 21.0, 60.0, 105.0),
    ),
    "L1": (
        (1, 18, 22, 35, 50, 52, 75, 95),
        (0.07, 3.9, 3.8, 7.0, 6.0, 3.7, 8.0, 19.0),
    ),
    "L2": (
        (1, 17, 28, 31, 45, 60, 80, 95),
        (0.001, 0.12, 1.4, 0.8, 2.6, 4.1, 6.3, 10.5),
    ),
    "L3": (
        (1, 17, 28, 31, 45, 60, 80, 95),
        (0.001, 0.12, 0.55, 0.7, 2.1, 3.5, 5.4, 9.0),
    ),
}
