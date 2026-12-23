// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#ifndef PROPAGON_PROPAGONMAC_H
#define PROPAGON_PROPAGONMAC_H

#include "Propagon.h"

#include "inet/linklayer/base/MacProtocolBase.h"

namespace propagon
{

/// The end of the 5G network in a node; see PropagonMac.ned.
class PropagonMac : public inet::MacProtocolBase
{
  public:
    /// Number of the phone, -1: the gateway.
    int number() const { return m_number; }

    /// The phone or the gateway.
    omnetpp::cModule* node() const { return hostModule; }

    /// Does one of the interfaces of the node have this address?
    bool hasAddress(const inet::Ipv4Address& address) const;

    /// A packet has crossed the network.
    void arrive(inet::Packet* packet, omnetpp::simtime_t delay);

    /// A packet from here is lost.
    void lose(inet::Packet* packet, inet::PacketDropReason reason);

  protected:
    int numInitStages() const override { return inet::NUM_INIT_STAGES; }
    void initialize(int stage) override;
    void configureNetworkInterface() override;
    void handleUpperPacket(inet::Packet* packet) override;

  private:
    Propagon* m_propagon = nullptr;
    int m_number = -1;
};

} // namespace propagon

#endif // PROPAGON_PROPAGONMAC_H
