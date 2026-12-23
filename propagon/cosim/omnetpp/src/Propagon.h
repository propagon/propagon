// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#ifndef PROPAGON_PROPAGON_H
#define PROPAGON_PROPAGON_H

#include "propagon-client.h"

#include "inet/common/SimpleModule.h"
#include "inet/common/packet/Packet.h"
#include "inet/mobility/contract/IMobility.h"
#include "inet/networklayer/ipv4/Ipv4Header_m.h"

#include <fstream>
#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

namespace inet::physicallayer
{
class IRadio;
}

namespace propagon
{

class PropagonMac;

/// The connection to Propagon and its 5G network; see Propagon.ned.
class Propagon : public inet::SimpleModule
{
  public:
    ~Propagon() override;

    /// Call Propagon; an error on either side ends the simulation.
    template <typename F>
    auto ask(F question) -> decltype(question())
    {
        try
        {
            return question();
        }
        catch (const omnetpp::cException&)
        {
            throw;
        }
        catch (const std::exception& e)
        {
            throw omnetpp::cRuntimeError(this, "%s", e.what());
        }
    }

    /// The connection itself, for calls within ask().
    Client& client();

    /// A node, by a number made from its path, and a place where it is now.
    /// The random channels of Propagon belong to these numbers, so a link
    /// keeps its channel when other modules come and go.
    struct End
    {
        uint32_t node;
        inet::Coord at;
    };

    /// The node that a mobility module moves, at `at`.
    End end(const inet::IMobility* mobility, const inet::Coord& at);

    /// The node of a radio with this id, also when it is gone (nullptr) and
    /// its signal is still on the way.
    End end(const inet::physicallayer::IRadio* radio, int id, const inet::Coord& at);

    /// Gain and delay between two nodes now. `frequency`: Hz, 0: that of the
    /// channel of Propagon.
    Gain gain(const End& a, const End& b, double frequency);

    /// The rays between two nodes now, from the lower number to the higher.
    std::vector<Ray> rays(const End& a, const End& b, double frequency);

    /// An interface enters the network: that of the gateway, or of the phone
    /// with this number, or of the next one (-1). Returns the number.
    int join(PropagonMac* mac, bool gateway, int phone);

    /// An IPv4 packet enters the network.
    void send(PropagonMac* from, inet::Packet* packet);

  protected:
    int numInitStages() const override { return inet::NUM_INIT_STAGES; }
    void initialize(int stage) override;
    void handleMessage(omnetpp::cMessage* msg) override;
    void finish() override;

  private:
    std::map<uint32_t, Vec> places() const;
    int findPhone(const inet::Ipv4Address& address);
    static std::vector<uint8_t> bytesOf(const inet::Packet* packet, const inet::Ipv4Header& ip);
    uint16_t flowOf(const std::vector<uint8_t>& bytes) const;
    void exchangeAt(double time);
    void exchange();

    std::unique_ptr<Client> m_client;
    std::unique_ptr<Memory> m_memory;
    std::map<uint32_t, int> m_nodes; // that asked for a channel, and the ids of their mobility modules
    std::map<int, uint32_t> m_numbers; // and their numbers, by the ids of their modules
    std::map<int, uint32_t> m_radios; // and those of the nodes of radios
    std::vector<PropagonMac*> m_phones;
    PropagonMac* m_gateway = nullptr;
    std::map<inet::Ipv4Address, int> m_addresses;
    std::map<uint16_t, uint16_t> m_ports;
    std::unordered_map<uint64_t, inet::Packet*> m_packets; // that Propagon has now
    std::vector<inet::Coord> m_places;
    std::ofstream m_log;
    omnetpp::cMessage* m_next = nullptr;
    double m_due = 0; // when Propagon wants to be asked
};

} // namespace propagon

#endif // PROPAGON_PROPAGON_H
