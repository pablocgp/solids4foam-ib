/*---------------------------------------------------------------------------*\
License
    This file is part of solids4foam.

    solids4foam is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by the
    Free Software Foundation, either version 3 of the License, or (at your
    option) any later version.

    solids4foam is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
    General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with solids4foam.  If not, see <http://www.gnu.org/licenses/>.

Class
    LRE

Description
    The LRE method is used to estimate the derivatives of an interpolation
    function. It provides a truncated Taylor expansion of the function
    by approximating the derivatives. The Taylor series includes terms for
    the function value and its partial derivatives with respect
    to each variable.

    Cells are added to the stencil in layers. Face stencil is build using
    face cells stencils.

    Source:
        Castrillo P, Canelas A, Schillaci E, Rigola J, Oliva A. High-order
        finite volume method for linear elasticity on unstructured meshes.
        Comput Struct, 2022.

Author
    Ivan Batistic, UCD.
    Philip Cardiff, UCD. All rights reserved.

SourceFiles
    LRE.C

\*---------------------------------------------------------------------------*/

#ifndef LRE_H
#define LRE_H

#include "fvMesh.H"
#include "globalIndex.H"
#include <Eigen/Dense>
#include "tensorList.H"


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
                     Class LRE Declaration
\*---------------------------------------------------------------------------*/

class LRE
{
public:

        // Symmetric third-order tensor with 10 components
        using symmTensor3Order = FixedList<scalar,10>;

        //- Weight functions
        enum weightFunction
        {
            ONE,
            LINEAR,
            INV_DIST,
            RAD_SYMM_EXP
        };

        //- Weight funtions names
        static const Enum<weightFunction> weightFunctionNames_;

        //- Evaluates the cubic (third–order) contraction of a fully symmetric
        //  rank–3 tensor T with a displacement vector d, i.e. T_ijk*d_i*d_j*d_k
        static scalar cubicForm
        (
            const symmTensor3Order& T,
            const vector& d,
            const bool twoD
        );

private:
    // Private data

        //- Const reference to the mesh
        const fvMesh& mesh_;

        //- Include patch in the stencils
        const boolList includePatchInStencils_;

        //- Patches that should be treated like a symmetry plane for the
        //  purpose of stencil construction (mirror-ghost cells with the
        //  field value copied across the face). Use this for scalar fields
        //  with zeroGradient BCs to recover full high-order convergence at
        //  the boundary; the geometric polyPatch type alone (e.g. plain
        //  "patch") does not carry that information, so the LRE caller
        //  declares the relevant patch names through the dictionary entry
        //  `mirrorPatches`. Patches listed here must also have
        //  includePatchInStencils == false.
        const boolList mirrorPatchInStencils_;

        //- Order of interpolation
        const label N_;

        //- Number of layers in the stencils
        const label nLayers_;

        //- Numbers of cells in the stencil, in addition to the minimum number
        //  required for some N
        const label Nn_;

        //- Kernel shape parameter
        const scalar k_;

        //- Weight function
        const weightFunction weightFunction_;

        //- Maxium stencil size: used for initialising dynamic lists
        const label maxStencilSize_;

        //- Global cell addressing object for converting between local and
        //  global indices
        const globalIndex globalCells_;

        //- Use QR decomposition to solve the least squares problem; if false,
        //  use Cholesky decomposition to solve the normal equations
        //  QR is more stable (to round-off error) but more expensive
        const Switch useQRDecomposition_;

        //- Use new parallelised global cell stencils approach
        //  Once this has been verified, we can remove this flag and make this
        //  the default method
        const Switch useGlobalStencils_;

        //- Calculate the condition number field
        const Switch calcConditionNumber_;

        //- Cell condition number field of the least squares system
        mutable autoPtr<volScalarField> cellConditionNumberPtr_;

        //- Face condition number field of the least squares system
        mutable autoPtr<surfaceScalarField> faceConditionNumberPtr_;

        //- Least squares cell stencils
        mutable autoPtr<List<DynamicList<label>>> stencilsPtr_;

        //- Cell boundary face indices
        mutable autoPtr<List<DynamicList<label>>> stencilsBoundaryFacesPtr_;

        //- Least squares global cell stencils
        //  This is a labelList for each cell on this processor, containing the
        //  global cell indices of all cells in its stencil, including those on
        //  other processors
        //  The globalCells object can be used to check if a cell is local or
        //  not and to convert between global and local indices
        mutable autoPtr<labelListList> globalCellStencilsPtr_;

        //- Least squares global face stencils
        //  This is a labelList for each face (internal and boundary) on this
        //  processor, containing the global cell indices of all cells in its
        //  stencil, including those on other processors
        //  The globalCells object can be used to check if a cell is local or
        //  not and to convert between global and local indices
        mutable autoPtr<labelListList> globalFaceStencilsPtr_;

        //- Cell centre interpolation coefficients
        mutable autoPtr<CompactListList<scalar>> QRInterpCoeffsPtr_;

        //- Cell centre gradient coefficients
        mutable autoPtr<CompactListList<vector>> QRGradCoeffsPtr_;

        //- Cell centre Hessian tensor coefficients
        mutable autoPtr<CompactListList<symmTensor>> cellHessianCoeffsPtr_;

        //- Cell centre third derivative tensor coefficients
        mutable autoPtr<CompactListList<symmTensor3Order>> cellThirdDerivCoeffsPtr_;

        //- QR Gradient face Gauss points coefficients
        mutable autoPtr<List<CompactListList<vector>>> QRGradFaceGPCoeffsPtr_;

        //- Cholesky decomposition
        mutable autoPtr<List<Eigen::LLT<Eigen::MatrixXd>>> choleskyPtr_;

        //- Qhat matrix needed for Cholesky decomposition
        mutable autoPtr<List<Eigen::MatrixXd>> QhatPtr_;

        //- sqrtW matrix needed for Cholesky decomposition
        mutable autoPtr
        <
            List<Eigen::DiagonalMatrix<double, Eigen::Dynamic>>
        > sqrtWPtr_;

        //- Face quadrature points
        mutable autoPtr<CompactListList<point>> faceQuadPointsPtr_;

        //- Face quadrature points weights
        mutable autoPtr<CompactListList<scalar>> faceQuadWeightPtr_;

        //- Cell quadrature points
        mutable autoPtr<CompactListList<point>> cellQuadPointsPtr_;

        //- Cell quadrature points weights
        mutable autoPtr<CompactListList<scalar>> cellQuadWeightPtr_;

    // Private Member Functions

        //- Make the least squares cell stencils
        void makeGlobalCellStencils() const;

        //- Make the least squares face stencils
        void makeGlobalFaceStencils() const;

        //- Least squares cell stencils
        void makeStencils() const;

        //- Return the least squares cell stencils
        const List<DynamicList<label>>& stencils() const;

        //- Weight funtcion
        scalar weight(const scalar d, const scalar maxDist) const;

        //- Return minimum number of points in stencil for order N_
        label minNn() const;

        //- Calculate exponents for the Tayler series expansion terms
        void generateExponents
        (
            const label N,
            DynamicList<FixedList<label, 3>>& exponents
        ) const;

        //- Return the row index for exponent (i,j,k) in the generated
        //  Taylor basis
        label rowOf
        (
            const List<FixedList<label, 3>>& exponents,
            label i,
            label j,
            label k
        ) const;

        //- Calculate coefficients for the QR decomposition approach
        void calcQRCoeffs() const;

        //- Calculate coefficients for the QR decomposition approach using the
        //  the global cell stencils
        void calcGlobalQRCoeffs() const;

        //- Calculate coefficients for the QR decomposition approach using the
        //  global cell stencils for the faces
        void calcGlobalQRFaceCoeffs() const;

        //- Calculate coefficients for the QR decomposition approach at face
        //  Gauss points using the global cell stencils for the faces
        void calcGlobalQRFaceGPCoeffs() const;

        //- Calculate coefficients for the Cholesky decomposition approach
        void calcCholeskyCoeffs() const;

        //- Calculate coefficients for the Cholesky decomposition approach using
        //  the global cell stencils
        void calcGlobalCholeskyCoeffs() const;

        //- Calculate face quadrature points and corresponding weights in 3D
        void calcFaceQuadPointsAndWeights3D() const;

        //- Calculate face quadrature points and corresponding weights in 2D
        void calcFaceQuadPointsAndWeights2D() const;

        //- Calls the corresponding funtion for 3D or for 2D meshes
        void calcFaceQuadPointsAndWeights() const;

        //- Calculate cell quadrature points and corresponding weights in 3D
        void calcCellQuadPointsAndWeights3D() const;

        //- Calculate cell quadrature points and corresponding weights in 2D
        void calcCellQuadPointsAndWeights2D() const;

        //- Calls the corresponding funtion for 3D or for 2D meshes
        void calcCellQuadPointsAndWeights() const;

        //- Return the interpolation coefficients
        const CompactListList<scalar>& QRInterpCoeffs() const;

        //- Return the cell boundary face indices
        const List<DynamicList<label>>& stencilsBoundaryFaces() const;

        //- Return Cholesky matrices
        const List<Eigen::LLT<Eigen::MatrixXd>>& cholesky() const;

        //- Return Qhat matirces used by the Cholesky decomposition approach
        const List<Eigen::MatrixXd>& Qhat() const;

        //- Return sqrtW weight matirces used by the Cholesky decomposition
        //  approach
        const List<Eigen::DiagonalMatrix<double, Eigen::Dynamic>>&
            sqrtW() const;

        //- Return the cell condition number field
        volScalarField& cellConditionNumber() const;

        //- Return the face condition number field
        surfaceScalarField& faceConditionNumber() const;

        //- Make the cell condition number field
        void makeCellConditionNumber() const;

        //- Make the face condition number field
        void makeFaceConditionNumber() const;

        //- Request data for off-processor cells in the stencils
        //  Given the local processor field data, return a map containing
        //  the field data from other processors that is required for the local
        //  processor cell stencils
        template<class Type>
        void requestGlobalStencilData
        (
            const Field<Type>& localField,
            Map<Type>& globalField
        ) const;


        //- Build mirrorPatchInStencils_ from the dictionary entry
        //  `mirrorPatches` (a wordList of patch names). Unknown names
        //  trigger a FatalError so that typos are not silently ignored.
        //  If the entry is absent, the returned list is all-false.
        static boolList lookupMirrorPatchInStencils
        (
            const fvMesh& mesh,
            const dictionary& dict
        );

        //- Disallow default bitwise copy construct
        LRE(const LRE&);

        //- Disallow default bitwise assignment
        void operator=(const LRE&);


public:

    //- Runtime type information
    TypeName("LRE");

    // Constructors

        //- Construct from components
        LRE
        (
            const fvMesh& mesh,
            const boolList& includePatchInStencils,
            const dictionary& dict
        );

    // Destructor

        virtual ~LRE();


    // Member Functions

            //- Return reference to mesh
            const fvMesh& mesh() const
            {
		return mesh_;
	    }

            //- Const access tot he weight function enum
            const weightFunction& weightFunc() const
            {
                return weightFunction_;
            }

            //- Return order of accuracy
            label order() const {return N_;};

            //- Return overall cell stencil size using cell faces stencils
            tmp<labelField> cellFacesStencilSize() const;

            //- Return the face quadrature weights
            const CompactListList<scalar>& faceQuadWeight() const;

            //- Return the face quadrature points
            const CompactListList<point>& faceQuadPoints() const;

            //- Return the cell quadrature weights
            const CompactListList<scalar>& cellQuadWeight() const;

            //- Return the cell quadrature points
            const CompactListList<point>& cellQuadPoints() const;

            //- Return the least squares face cell stencils
            const labelListList& globalFaceStencils() const;

            //- Return the gradient face Gauss points coefficients
            const List<CompactListList<vector>>& QRGradFaceGPCoeffs() const;

        // Edit

            //- Calculate the gradient of a volVectorField
            tmp<volTensorField> grad(const volVectorField& D) const;

            //- Calculate the hessian tensor at the cell centres for the given
            //  scalar field
            tmp<volSymmTensorField> hessian(const volScalarField& s) const;

            //- Calculate the third order tensor at the cell centres for the
            //  given scalar field
            autoPtr<List<symmTensor3Order>> thirdDeriv(const volScalarField& s) const;

            //- Calculate the face gradient of a volVectorField
            tmp<surfaceTensorField> fGrad(const volVectorField& D) const;

            //- Calculate the face Gauss points gradient of a volVectorField
            autoPtr<List<List<tensor>>> gradDQuad
            (
                const volVectorField& D
            ) const;

            //- Calculate the gradient of a volVectorField using QR
            //  decomposition
            tmp<volTensorField> gradQR(const volVectorField& D) const;

            //- Calculate the gradient of a volVectorField using QR
            //  decomposition using the global cell stencils
            tmp<volTensorField> gradGlobalQR(const volVectorField& D) const;

            //- Calculate the gradient of a volVectorField using Cholesky
            //  decomposition
            tmp<volTensorField> gradCholesky(const volVectorField& D) const;

            //- Calculate the gradient of a volVectorField using Cholesky
            //  decomposition using the global cell stencils
            tmp<volTensorField> gradGlobalCholesky(const volVectorField& D) const;
        
        // Edit Pablo C

            //- Return the least squares global cell stencils
            const labelListList& globalCellStencils() const;

            //- Return the gradient coefficients
            const CompactListList<vector>& QRGradCoeffs() const;
            
            //- Return the cell centres Hessian coeffs
            const CompactListList<symmTensor>&  cellHessianCoeffs() const;

            //- Return the cell centres third derivative coeffs
            const CompactListList<symmTensor3Order>& cellThirdDerivCoeffs() const;

            //- Calculate the gradient of a volScalarField
            tmp<volVectorField> grad(const volScalarField& V) const;

            //- Calculate the face Gauss points gradient of a volScalarField
            autoPtr<List<List<vector>>> gradScalarFaceQuad
            (
                const volScalarField& V
            ) const;

            //- Calculate the gradient of a volScalarField using QR
            //  decomposition
            tmp<volVectorField> gradQR(const volScalarField& V) const;

            //- Calculate the gradient of a volScalarField using QR
            //  decomposition using the global cell stencils
            tmp<volVectorField> gradGlobalQR(const volScalarField& V) const;

            //- Calculate the gradient of a volScalarField using Cholesky
            //  decomposition
            tmp<volVectorField> gradCholesky(const volScalarField& V) const;

            //- Calculate the gradient of a volScalarField using Cholesky
            //  decomposition using the global cell stencils
            tmp<volVectorField> gradGlobalCholesky(const volScalarField& V) const;

            //- Integrate a vector field already evaluated at face Gauss
            //  points into a surfaceVectorField, contracting the quadrature
            //  vector with the conductivity tensor evaluated at the face.
            //
            //  Parameters:
            //    quadVector — for each face, the list of vector values at
            //                 each face Gauss point. Caller is responsible
            //                 for storing here the gradient (or any vector)
            //                 evaluated at the GP.
            //    quadW      — face Gauss weights (use faceQuadWeight()).
            //    mesh       — finite-volume mesh.
            //    Cf         — conductivity tensor interpolated at the faces
            //                 (e.g. fvc::interpolate(conductivity)). Using
            //                 a surfaceTensorField avoids the previous bug
            //                 of evaluating C at the owner cell only.
            //
            //  The output dimensions are conductivity.dimensions() *
            //  quadVector.dimensions() * dimArea (since the Gauss weight
            //  already carries the face Jacobian, the area factor here is
            //  implicit in quadW).
            surfaceVectorField surfaceIntegrateVector
            (
                const List<List<vector>>& quadVector,
                const CompactListList<scalar>& quadW,
                const fvMesh& mesh,
                const surfaceTensorField& Cf
            );

            //- Lumped (diagonal) mass matrix for a scalar transport
            //  equation rho c dV/dt = ... :
            //
            //      M_PP = rhoCp[P] * volume(P)
            //
            //  Off-diagonal entries are zero by construction. Callers
            //  typically combine this with the stiffness matrix assembled by
            //  assembleStiffnessMatrixCoeffs() to build A = M/dt - theta*K
            //  inside a theta-method time stepper.
            tmp<scalarField> assembleLumpedMassMatrix
            (
                const volScalarField& rhoCp
            ) const;

            //- Assemble the stiffness matrix entries for the symmetric
            //  diffusion-like operator
            //
            //      (K V)_P = integral over dOmega_P of n . (Cf . grad V) dA
            //
            //  using LRE face-Gauss quadrature. For each local owner cell P,
            //  the routine fills:
            //
            //      rowGlobalCols[P] — global cell indices that contribute to
            //                         row P of K (columns of the sparse row).
            //      rowValues[P]     — corresponding scalar K_{P,m} entries
            //                         aligned with rowGlobalCols[P].
            //      rhs[P]           — running sum of the Dirichlet boundary
            //                         contribution that has already been
            //                         absorbed into the right-hand side
            //                         (i.e. K times the prescribed boundary
            //                         value at fixedValue/fixedVoltage
            //                         patches). Caller adds rhs to the RHS
            //                         of the linear system.
            //
            //  Sign convention: K_{P,m} is the *positive* assembly of the
            //  boundary integral on the LHS, so the discrete equation reads
            //
            //      M/dt * V^{n+1} = M/dt * V^n + theta * K V^{n+1}
            //                                 + (1-theta) * K V^n
            //                                 + theta * rhs^{n+1}
            //                                 + (1-theta) * rhs^n + S
            //
            //  for a Crank-Nicolson-like scheme. The user adapts signs as
            //  required by the scheme.
            //
            //  Boundary handling:
            //    empty patches        — skipped.
            //    zeroGradient patches — contribute zero to K and rhs.
            //    fixedValue / fixedVoltage — the ghost stencil entry built
            //      by calcGlobalQRFaceGPCoeffs is folded into rhs[P] using
            //      the prescribed face/Gauss-point value.
            //    symmetry / processor — currently not supported in this
            //      assembly path (rejected with FatalError).
            //
            //  Cf must be supplied already interpolated onto the faces
            //  (e.g. fvc::interpolate(C)). The face Gauss weights are
            //  normalised to 1 over the face, so the face area |Sf| is
            //  applied explicitly inside this routine.
            void assembleStiffnessMatrixCoeffs
            (
                const volScalarField& V,
                const surfaceTensorField& Cf,
                List<List<label>>& rowGlobalCols,
                List<List<scalar>>& rowValues,
                scalarField& rhs
            ) const;
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#ifdef NoRepository
    #include "LRETemplates.C"
#endif

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
