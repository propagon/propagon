// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#ifndef PROPAGON_PROPAGONPATHLOSS_H
#define PROPAGON_PROPAGONPATHLOSS_H

#include "Propagon.h"

#include "inet/common/Module.h"
#include "inet/physicallayer/wireless/common/contract/packetlevel/IPathLoss.h"

namespace propagon
{

/// The channel of Propagon for the radio medium of INET; see PropagonPathLoss.ned.
class PropagonPathLoss : public inet::Module, public inet::physicallayer::IPathLoss
{
  public:
    std::ostream& printToStream(std::ostream& stream, int level, int evFlags = 0) const override;
    inet::Ptr<const inet::physicallayer::IReceptionPathLoss>
    computeReceptionPathLoss(const inet::physicallayer::IRadio* receiver,
                             const inet::physicallayer::ITransmission* transmission,
                             const inet::physicallayer::IArrival* arrival) const override;

    /// NaN: the distance alone does not tell it.
    double computeDistancePathLoss(inet::mps speed, inet::Hz frequency, inet::m distance) const override;
    inet::m computeRange(inet::mps speed, inet::Hz frequency, double loss) const override;

  protected:
    void initialize(int stage) override;

  private:
    Propagon* m_propagon = nullptr;
    double m_frequency = 0;
    bool m_selective = false;
};

} // namespace propagon

#endif // PROPAGON_PROPAGONPATHLOSS_H
