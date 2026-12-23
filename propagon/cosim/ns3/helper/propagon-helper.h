// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#ifndef PROPAGON_HELPER_H
#define PROPAGON_HELPER_H

#include "ns3/net-device-container.h"
#include "ns3/node-container.h"
#include "ns3/propagon-network.h"
#include "ns3/spectrum-channel.h"

namespace ns3
{

/**
 * @ingroup propagon
 *
 * Connects nodes through the 5G network of Propagon, and makes spectrum
 * channels with its rays.
 */
class PropagonHelper
{
  public:
    /// Is this simulation running together with Propagon?
    static bool IsAvailable();

    /**
     * Give every phone, and the gateway, a device of the 5G network.
     *
     * @param phones in the order of the users in Propagon
     * @param gateway the node where the internet begins
     * @returns the devices: first the gateway, then the phones
     */
    NetDeviceContainer Install(NodeContainer phones, Ptr<Node> gateway);

    /// The network after Install.
    Ptr<PropagonNetwork> GetNetwork() const;

    /**
     * A spectrum channel with the channel matrices of Propagon, for devices
     * with antenna arrays such as those of 5G-LENA.
     *
     * @param frequency carrier frequency in Hz, 0: that of Propagon
     */
    static Ptr<SpectrumChannel> CreateSpectrumChannel(double frequency = 0);

  private:
    Ptr<PropagonNetwork> m_network;
};

} // namespace ns3

#endif // PROPAGON_HELPER_H
