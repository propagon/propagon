// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

package propagon;

import inet.common.Module;
import inet.physicallayer.wireless.common.contract.packetlevel.IPathLoss;

//
// The path loss between radios from the channel of Propagon: ray-traced in a
// scene, from TR 38.901 or another of its scenarios. Use it in a radio
// medium with `*.radioMedium.pathLoss.typename = "PropagonPathLoss"`; the
// network needs a ~Propagon module.
//
module PropagonPathLoss extends Module like IPathLoss
{
    parameters:
        string propagonModule = default("propagon"); // path of the ~Propagon module
        double frequency @unit(Hz) = default(0Hz); // carrier for which Propagon computes; 0: that of its channel, which the signals then have to have too (within 10 %)
        bool selective = default(false); // false: the path gain at the carrier; true: the sum of all rays at a frequency, so that the signals fade from place to place, and over their bandwidth in a dimensional medium with `analogModel.attenuateWithCenterFrequency = false`
        @class(PropagonPathLoss);
        @display("i=block/control");
}
