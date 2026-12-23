// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#ifndef PROPAGON_NETWORK_H
#define PROPAGON_NETWORK_H

#include "propagon-client.h"

#include "ns3/event-id.h"
#include "ns3/ipv4-address.h"
#include "ns3/traced-callback.h"
#include "ns3/vector.h"
#include "ns3/virtual-net-device.h"

#include <map>
#include <unordered_map>
#include <vector>

namespace ns3
{

/**
 * @ingroup propagon
 *
 * A 5G network that Propagon simulates while ns-3 runs. It connects the
 * devices of phones with the device of a gateway, and carries their IPv4
 * packets through its whole protocol stack and its radio.
 *
 * ns-3 leads: Propagon follows to the time at which something can come out of
 * the network, so packets arrive exactly when they would in Propagon alone.
 */
class PropagonNetwork : public Object
{
  public:
    static TypeId GetTypeId();
    PropagonNetwork();

    /// The end of the network where the internet begins.
    void SetGateway(Ptr<VirtualNetDevice> device);

    /// The next phone. Their order is that of the phones in Propagon.
    void AddPhone(Ptr<VirtualNetDevice> device);

    /// Packets from or to this UDP or TCP port belong to the flow with this
    /// name in Propagon. All others take the first flow.
    void AssignPort(uint16_t port, const std::string& flow);

    /// Cell, RSRP and SINR of every phone now.
    std::vector<propagon::State> GetState();

    /// Signature of the trace sources: phone, is it uplink, packet, time in the network.
    typedef void (*PacketTracedCallback)(uint32_t phone, bool uplink, Ptr<const Packet> packet, Time delay);

  private:
    void DoInitialize() override;
    void DoDispose() override;
    bool Down(Ptr<Packet> packet, const Address& source, const Address& dest, uint16_t protocol);
    bool Up(uint32_t phone, Ptr<Packet> packet, const Address& source, const Address& dest, uint16_t protocol);
    bool Send(Ptr<Packet> packet, uint32_t phone, bool uplink, uint16_t protocol);
    int FindPhone(Ipv4Address address);
    void ExchangeAt(double time);
    void Exchange();
    void Last();

    Ptr<VirtualNetDevice> m_gateway;
    std::vector<Ptr<VirtualNetDevice>> m_phones;
    std::map<uint16_t, uint16_t> m_ports;
    std::map<Ipv4Address, uint32_t> m_addresses;
    std::unordered_map<uint64_t, Ptr<Packet>> m_packets; // that Propagon has now
    std::vector<propagon::Event> m_events;
    std::vector<Vector> m_places;
    double m_due = 0; // when Propagon wants to be asked
    EventId m_next;
    TracedCallback<uint32_t, bool, Ptr<const Packet>, Time> m_sent;
    TracedCallback<uint32_t, bool, Ptr<const Packet>, Time> m_arrived;
    TracedCallback<uint32_t, bool, Ptr<const Packet>, Time> m_dropped;
};

} // namespace ns3

#endif // PROPAGON_NETWORK_H
