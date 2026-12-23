// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

package propagon;

import inet.physicallayer.wireless.common.base.packetlevel.PropagationBase;

//
// Signals arrive with the first path of the channel of Propagon, which can
// be longer than the straight line. Use it in a radio medium with
// `*.radioMedium.propagation.typename = "PropagonPropagation"`; the network
// needs a ~Propagon module.
//
module PropagonPropagation extends PropagationBase
{
    parameters:
        string propagonModule = default("propagon"); // path of the ~Propagon module
        double frequency @unit(Hz) = default(0Hz); // as in ~PropagonPathLoss
        @class(PropagonPropagation);
}
